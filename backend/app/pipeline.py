"""Raw essay in, sentence verdicts with evidence out.

This is the offline feature pipeline rebuilt for a single document at request
time. The important property is that it produces **identical features** to
`data/extract_modelfree.py` and the Colab scoring notebook — a classifier fitted
on one set of numbers and served another is scoring noise, not degraded output.

The models load once at startup. GPT-2 and DistilGPT-2 together are about 800MB
in fp32 and run on CPU in a few seconds per essay, which is the whole reason for
choosing them (see docs/findings/07).
"""

from __future__ import annotations

import functools
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import spacy

from .model.detector import Detector
from .scoring.lm_probabilities import LMScorer, slice_to_sentence
from .signals.lexical_signals import essay_lexical_signals, lexical_signals
from .signals.rhythm_signals import context_rhythm, essay_rhythm, sentence_rhythm

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"

# Matches data/segment.py. Below this, per-sentence statistics are too noisy to
# stand behind and the detector abstains.
MIN_RELIABLE_WORDS = 8

# GPT-2's positional embeddings stop at 1024 tokens. Longer essays have their
# tail truncated rather than silently mis-scored; the API reports this.
MAX_TOKENS = 1024


@dataclass
class AnalysedSentence:
    text: str
    char_start: int
    char_end: int
    probability: float
    band: str
    reliable: bool
    evidence: list[dict]


@dataclass
class Analysis:
    sentences: list[AnalysedSentence]
    flagged_passages: list[dict]
    summary: dict
    truncated: bool


@functools.lru_cache(maxsize=1)
def _load():
    """Models, tokeniser and detector, loaded once per process."""
    nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
    gpt2 = LMScorer("gpt2")
    distil = LMScorer("distilgpt2")
    detector = Detector.load(ARTIFACTS)
    return nlp, gpt2, distil, detector


def _token_features(scores, char_start: int, char_end: int, prefix: str) -> dict:
    """Aggregate one sentence's token statistics.

    Must match the Colab notebook's `sentence_stats` exactly — same keys, same
    aggregations — or the features will not line up with what the model was
    trained on.
    """
    part = slice_to_sentence(scores, char_start, char_end)
    log_probs = part["log_probs"]

    if len(log_probs) == 0:
        return {
            f"{prefix}_mean_logprob": 0.0,
            f"{prefix}_logprob_sd": 0.0,
            f"{prefix}_min_logprob": 0.0,
            f"{prefix}_median_rank": 0.0,
            f"{prefix}_top1_rate": 0.0,
            f"{prefix}_top10_rate": 0.0,
            f"{prefix}_mean_entropy": 0.0,
            f"{prefix}_entropy_sd": 0.0,
        }

    ranks = part["ranks"]
    entropies = part["entropies"]

    return {
        f"{prefix}_mean_logprob": float(log_probs.mean()),
        f"{prefix}_logprob_sd": float(log_probs.std()),
        f"{prefix}_min_logprob": float(log_probs.min()),
        f"{prefix}_median_rank": float(np.median(ranks)),
        f"{prefix}_top1_rate": float((ranks == 1).mean()),
        f"{prefix}_top10_rate": float((ranks <= 10).mean()),
        f"{prefix}_mean_entropy": float(entropies.mean()),
        f"{prefix}_entropy_sd": float(entropies.std()),
    }


def _group_passages(sentences: list[AnalysedSentence]) -> list[dict]:
    """Merge runs of consecutive flagged sentences into passages.

    The brief is explicit that a single percentage is useless. Consecutive
    flagged sentences are one finding, not three — editing happens to
    paragraphs, so reporting passages matches how the text was actually
    produced.
    """
    passages, current = [], []

    for index, sentence in enumerate(sentences):
        if sentence.band == "likely_machine":
            current.append((index, sentence))
        elif current:
            passages.append(current)
            current = []
    if current:
        passages.append(current)

    return [
        {
            "start_sentence": run[0][0],
            "end_sentence": run[-1][0],
            "char_start": run[0][1].char_start,
            "char_end": run[-1][1].char_end,
            "n_sentences": len(run),
            "mean_probability": float(np.mean([s.probability for _, s in run])),
            "text": " ".join(s.text for _, s in run),
        }
        for run in passages
    ]


def analyse(text: str) -> Analysis:
    nlp, gpt2, distil, detector = _load()

    doc = nlp(text)
    spans = [s for s in doc.sents if s.text.strip()]

    if not spans:
        return Analysis([], [], {"n_sentences": 0, "n_flagged": 0}, False)

    texts = [s.text.strip() for s in spans]

    # Score a whitespace-normalised copy, not the pasted text.
    #
    # The training features were extracted from `" ".join(sentences)`, so
    # newlines and repeated spaces were collapsed before GPT-2 ever saw them.
    # Scoring the raw text instead gives the tokeniser different input — "\n\n"
    # and " " are different tokens — and shifts every boundary after the first
    # paragraph break. The features then no longer mean what the model was
    # fitted on.
    #
    # Two sets of offsets therefore exist, deliberately:
    #   - `scoring_*` index into the normalised text, and are what the language
    #     model sees
    #   - `span.start_char` / `end_char` index into what the user pasted, and
    #     are what the interface highlights
    scoring_text = " ".join(texts)
    scoring_spans, cursor = [], 0
    for sentence_text in texts:
        scoring_spans.append((cursor, cursor + len(sentence_text)))
        cursor += len(sentence_text) + 1  # the joining space

    # Scored in document context, not sentence by sentence: predictability only
    # means something relative to what came before, and a sentence scored cold
    # looks more surprising than it is.
    gpt2_scores = gpt2.score(scoring_text)
    distil_scores = distil.score(scoring_text)
    truncated = len(gpt2.tokenizer(scoring_text)["input_ids"]) > MAX_TOKENS

    lengths = [len(t.split()) for t in texts]
    essay_level = {**essay_rhythm(lengths), **essay_lexical_signals(texts)}

    rows = []
    for position, span in enumerate(spans):
        sentence_text = texts[position]
        score_start, score_end = scoring_spans[position]
        rows.append(
            {
                "sentence_id": f"s{position:04d}",
                "n_words": lengths[position],
                "reliable": lengths[position] >= MIN_RELIABLE_WORDS,
                **sentence_rhythm(sentence_text),
                **context_rhythm(lengths, position),
                **lexical_signals(sentence_text),
                **essay_level,
                **_token_features(gpt2_scores, score_start, score_end, "gpt2"),
                **_token_features(distil_scores, score_start, score_end, "distil"),
            }
        )

    frame = pd.DataFrame(rows)

    # Any feature the model expects but this path did not produce would be
    # silently filled with a wrong value, so fail loudly instead.
    missing = set(detector.features) - set(frame.columns)
    if missing:
        raise RuntimeError(f"pipeline did not produce required features: {sorted(missing)}")

    verdicts = detector.verdicts(frame)

    analysed = [
        AnalysedSentence(
            text=span.text.strip(),
            char_start=span.start_char,
            char_end=span.end_char,
            probability=verdict.probability,
            band=verdict.band,
            reliable=bool(frame.iloc[i]["reliable"]),
            evidence=[asdict(e) for e in verdict.evidence],
        )
        for i, (span, verdict) in enumerate(zip(spans, verdicts))
    ]

    passages = _group_passages(analysed)
    n_flagged = sum(1 for s in analysed if s.band == "likely_machine")
    n_leaning = sum(1 for s in analysed if s.band == "leaning_machine")
    n_uncertain = sum(1 for s in analysed if s.band == "uncertain")

    return Analysis(
        sentences=analysed,
        flagged_passages=passages,
        summary={
            "n_sentences": len(analysed),
            "n_flagged": n_flagged,
            "n_leaning": n_leaning,
            "n_uncertain": n_uncertain,
            "n_passages": len(passages),
            # Deliberately no overall percentage. "73% AI" gives a reader
            # nothing to act on or argue with; passages and evidence do.
            "threshold": detector.threshold,
        },
        truncated=truncated,
    )
