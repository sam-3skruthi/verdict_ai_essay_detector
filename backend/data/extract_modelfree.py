"""Compute the model-free features (families B and C) for the whole corpus.

Runs anywhere — no model weights, no GPU. Its output is a complete feature table
that the classifier can already be trained on, which gives us a model-free
baseline. When token-probability features arrive from Colab they join this table,
and the difference between the two runs is the measured contribution of the
language model rather than an assumption about it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.signals.lexical_signals import essay_lexical_signals, lexical_signals
from app.signals.rhythm_signals import context_rhythm, essay_rhythm, sentence_rhythm

BUILD = Path("backend/data/build")


def main() -> None:
    sentences = pd.read_parquet(BUILD / "sentences.parquet")
    sentences = sentences.sort_values(["essay_id", "position"]).reset_index(drop=True)

    rows = []
    for essay_id, group in sentences.groupby("essay_id", sort=False):
        texts = group["text"].tolist()
        lengths = group["n_words"].tolist()

        # Whole-essay context, computed once and attached to each sentence.
        essay_features = {**essay_rhythm(lengths), **essay_lexical_signals(texts)}

        for position, (_, sentence) in enumerate(group.iterrows()):
            features = {
                "sentence_id": sentence["sentence_id"],
                **sentence_rhythm(sentence["text"]),
                **context_rhythm(lengths, position),
                **lexical_signals(sentence["text"]),
                **essay_features,
            }
            rows.append(features)

    features = pd.DataFrame(rows)

    # Carry the labels through so downstream steps need no join.
    label_columns = [
        "sentence_id", "essay_id", "position", "text", "n_words", "reliable",
        "origin", "domain", "writer", "evasive", "split",
    ]
    features = sentences[label_columns].merge(features, on="sentence_id")

    features.to_parquet(BUILD / "features_modelfree.parquet", index=False)

    feature_columns = [c for c in features.columns if c not in label_columns]
    print(f"{len(features)} sentences x {len(feature_columns)} features")
    print(f"  -> {BUILD / 'features_modelfree.parquet'}")

    print("\nany NaN or infinite values?")
    bad = features[feature_columns]
    n_nan = int(bad.isna().sum().sum())
    n_inf = int((bad.abs() == float("inf")).sum().sum())
    print(f"  NaN: {n_nan}, inf: {n_inf}", "— clean" if n_nan == n_inf == 0 else "— NEEDS FIXING")

    print("\nmean by origin (features that differ most):")
    by_origin = features.groupby("origin")[feature_columns].mean()
    spread = (by_origin.loc["machine"] - by_origin.loc["human"]).abs() / (
        by_origin.std() + 1e-9
    )
    for name in spread.sort_values(ascending=False).head(8).index:
        h, m, p = (by_origin.loc[o, name] for o in ["human", "machine", "polished"])
        print(f"  {name:<26} human {h:8.4f}  machine {m:8.4f}  polished {p:8.4f}")


if __name__ == "__main__":
    main()
