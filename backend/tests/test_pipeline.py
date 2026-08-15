"""Pipeline tests that do not need model weights.

The scoring models cannot be downloaded in every environment, and the parts most
likely to break silently — the feature contract and the passage grouping — do
not depend on them. A fake scorer stands in for the language models so these can
run anywhere.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.model.detector import Detector, LIKELY_HUMAN_MAX
from app.pipeline import AnalysedSentence, _group_passages, _token_features
from app.scoring.lm_probabilities import TokenScores

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"


def fake_scores(n_tokens: int = 20) -> TokenScores:
    return TokenScores(
        token_ids=np.arange(n_tokens),
        log_probs=np.linspace(-1, -5, n_tokens),
        ranks=np.arange(1, n_tokens + 1, dtype=float),
        entropies=np.linspace(0.5, 3.0, n_tokens),
        char_spans=[(i * 5, i * 5 + 4) for i in range(n_tokens)],
    )


def sentence(band: str, index: int) -> AnalysedSentence:
    return AnalysedSentence(
        text=f"sentence {index}",
        char_start=index * 10,
        char_end=index * 10 + 9,
        probability=0.99 if band == "likely_machine" else 0.01,
        band=band,
        reliable=True,
        evidence=[],
    )


class TestTokenFeatures:
    def test_produces_every_expected_key(self):
        features = _token_features(fake_scores(), 0, 50, "gpt2")
        assert set(features) == {
            "gpt2_mean_logprob", "gpt2_logprob_sd", "gpt2_min_logprob",
            "gpt2_median_rank", "gpt2_top1_rate", "gpt2_top10_rate",
            "gpt2_mean_entropy", "gpt2_entropy_sd",
        }

    def test_empty_span_returns_zeros_not_nan(self):
        # A sentence the tokeniser produced no tokens for must not poison the
        # feature vector with NaN, which would propagate silently.
        features = _token_features(fake_scores(), 10_000, 10_100, "gpt2")
        assert all(v == 0.0 for v in features.values())
        assert not any(np.isnan(v) for v in features.values())

    def test_top1_rate_counts_only_rank_one(self):
        features = _token_features(fake_scores(20), 0, 100, "gpt2")
        assert features["gpt2_top1_rate"] == pytest.approx(1 / 20)


class TestPassageGrouping:
    def test_consecutive_flags_merge_into_one_passage(self):
        sentences = [
            sentence("likely_human", 0),
            sentence("likely_machine", 1),
            sentence("likely_machine", 2),
            sentence("likely_human", 3),
        ]
        passages = _group_passages(sentences)
        assert len(passages) == 1
        assert passages[0]["n_sentences"] == 2

    def test_separated_flags_stay_separate(self):
        sentences = [
            sentence("likely_machine", 0),
            sentence("likely_human", 1),
            sentence("likely_machine", 2),
        ]
        assert len(_group_passages(sentences)) == 2

    def test_uncertain_breaks_a_passage(self):
        # An uncertain sentence is not evidence of machine authorship, so it
        # should not be swallowed into a flagged passage.
        sentences = [
            sentence("likely_machine", 0),
            sentence("uncertain", 1),
            sentence("likely_machine", 2),
        ]
        assert len(_group_passages(sentences)) == 2

    def test_no_flags_gives_no_passages(self):
        assert _group_passages([sentence("likely_human", i) for i in range(3)]) == []

    def test_passage_spans_cover_the_original_text(self):
        sentences = [sentence("likely_machine", 0), sentence("likely_machine", 1)]
        passage = _group_passages(sentences)[0]
        assert passage["char_start"] == sentences[0].char_start
        assert passage["char_end"] == sentences[-1].char_end


@pytest.mark.skipif(not (ARTIFACTS / "detector.joblib").exists(),
                    reason="detector artifact not built")
class TestDetectorContract:
    def test_excluded_features_are_absent(self):
        detector = Detector.load(ARTIFACTS)
        for excluded in ["essay_hapax_rate", "binoculars_ratio", "bigram_repeat_rate",
                         "essay_ttr", "essay_length_range_ratio"]:
            assert excluded not in detector.features

    def test_no_metadata_leaked_into_features(self):
        detector = Detector.load(ARTIFACTS)
        for leak in ["origin", "writer", "domain", "split", "n_sentences_in_essay"]:
            assert leak not in detector.features

    def test_likely_human_band_is_defensible(self):
        # An earlier version defined this band relative to the threshold, which
        # put its upper edge at 0.79 — labelling a sentence the model scores 79%
        # machine as "likely human".
        assert LIKELY_HUMAN_MAX <= 0.15
