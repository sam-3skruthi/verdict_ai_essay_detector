"""Prove the request-time pipeline reproduces the training features.

This is the failure the rest of the test suite cannot catch. Feature *names* are
already checked, so a missing column fails loudly. But the model was trained on
numbers from the Colab notebook and is served numbers from `app/pipeline.py`. If
those paths compute `gpt2_mean_logprob` differently — different aggregation,
tokenisation, or context window — the names still line up, nothing raises, and
every prediction is quietly wrong.

The check: run essays from the training corpus through the live pipeline and
compare the resulting features against the ones stored during training.

Needs model weights, so run it on a machine that can reach the model hub:

    python backend/verify_features.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

BUILD = Path("backend/data/build")

# Computed by the same functions in both paths, so these should match to
# floating-point noise. A real difference here is a bug.
STYLE_FEATURES = [
    "essay_length_cv", "essay_smoothness", "local_smoothness", "local_length_cv",
    "essay_informal_rate", "first_person_rate", "mean_word_length",
    "type_token_ratio", "discourse_marker_rate", "function_word_rate",
]

# These come from the language model. Both paths now score the same
# whitespace-normalised text, so they should agree closely. The tolerance
# allows only for floating-point variation between runs, not for a
# different tokenisation — a wider one would hide the bug this script exists
# to catch.
TOKEN_FEATURES = [
    "gpt2_mean_logprob", "gpt2_logprob_sd", "gpt2_top1_rate",
    "gpt2_median_rank", "gpt2_mean_entropy",
]

STYLE_TOLERANCE = 1e-6
TOKEN_TOLERANCE = 0.01


def build_live_frame(text: str) -> pd.DataFrame:
    """Rebuild exactly the frame `analyse()` hands to the detector."""
    import spacy

    from app.pipeline import _load, _token_features
    from app.signals.lexical_signals import essay_lexical_signals, lexical_signals
    from app.signals.rhythm_signals import context_rhythm, essay_rhythm, sentence_rhythm

    nlp, gpt2, distil, _ = _load()

    doc = nlp(text)
    spans = [s for s in doc.sents if s.text.strip()]
    texts = [s.text.strip() for s in spans]
    lengths = [len(t.split()) for t in texts]

    # Mirrors pipeline.analyse(): score the whitespace-normalised text, because
    # that is what the training features were extracted from.
    scoring_text = " ".join(texts)
    scoring_spans, cursor = [], 0
    for t in texts:
        scoring_spans.append((cursor, cursor + len(t)))
        cursor += len(t) + 1

    gpt2_scores = gpt2.score(scoring_text)
    distil_scores = distil.score(scoring_text)
    essay_level = {**essay_rhythm(lengths), **essay_lexical_signals(texts)}

    rows = []
    for i, t in enumerate(texts):
        start, end = scoring_spans[i]
        rows.append({
            "text": t,
            **sentence_rhythm(t),
            **context_rhythm(lengths, i),
            **lexical_signals(t),
            **essay_level,
            **_token_features(gpt2_scores, start, end, "gpt2"),
            **_token_features(distil_scores, start, end, "distil"),
        })
    return pd.DataFrame(rows)


def main(n_essays: int = 5) -> int:
    essays = pd.read_parquet(BUILD / "essays.parquet")
    style = pd.read_parquet(BUILD / "features_modelfree.parquet")
    token = pd.read_parquet(BUILD / "token_features.parquet")
    training = style.merge(token, on="sentence_id")

    # Short enough to avoid GPT-2's 1024-token truncation, which would make the
    # comparison fail for the wrong reason.
    candidates = essays[(essays.n_words > 80) & (essays.n_words < 350)]
    sample = candidates.sample(min(n_essays, len(candidates)), random_state=0)

    print(f"Comparing {len(sample)} essays: live pipeline vs stored training features")
    print(f"  style tolerance {STYLE_TOLERANCE}, token tolerance {TOKEN_TOLERANCE}\n")

    failures = []

    for _, essay in sample.iterrows():
        live = build_live_frame(essay.text)
        stored = training[training.essay_id == essay.essay_id].sort_values("position")

        print(f"  {essay.essay_id} ({essay.n_words} words)")

        if len(live) != len(stored):
            print(f"    FAIL sentence count: live {len(live)} vs stored {len(stored)}")
            failures.append((essay.essay_id, "sentence count"))
            continue

        mismatched_text = sum(
            1 for a, b in zip(live.text, stored.text) if a.strip() != b.strip()
        )
        if mismatched_text:
            print(f"    FAIL {mismatched_text} sentences segmented differently")
            failures.append((essay.essay_id, "segmentation"))
            continue

        for feature, tolerance, kind in (
            [(f, STYLE_TOLERANCE, "style") for f in STYLE_FEATURES]
            + [(f, TOKEN_TOLERANCE, "token") for f in TOKEN_FEATURES]
        ):
            if feature not in stored.columns or feature not in live.columns:
                continue
            diff = np.abs(live[feature].to_numpy() - stored[feature].to_numpy())
            worst = float(diff.max())
            if worst > tolerance:
                print(f"    FAIL {kind:<6} {feature:<24} max diff {worst:.6f}")
                failures.append((essay.essay_id, feature))

        if not any(f[0] == essay.essay_id for f in failures):
            print(f"    ok  {len(stored)} sentences, all features within tolerance")

    print()
    if failures:
        print(f"MISMATCH on {len(failures)} checks — the served features do not match")
        print("the trained ones. Predictions from this build are not trustworthy.")
        for essay_id, what in failures[:10]:
            print(f"  {essay_id}: {what}")
        return 1

    print("Request-time features match training features on every essay checked.")
    print("The model is being served the numbers it was fitted on.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
