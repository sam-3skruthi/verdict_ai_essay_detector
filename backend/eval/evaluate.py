"""Evaluate the detector, including the parts that are uncomfortable.

The brief asks for accuracy on our own test set, three essays the detector gets
confidently wrong with an explanation, and an honest answer on whether it flags
writers who learned English as a second language. All three are here.

Two reporting decisions worth stating:

**Accuracy comes from the held-out test split.** Fairness comes from every human
essay in the corpus. Different populations, deliberately: the test split holds
13 native and 17 non-native essays, and a false-positive rate estimated from
that has a confidence interval spanning tens of points. Bias is a question about
how the model treats two groups, which is answerable on data it was fitted on;
accuracy is not.

**Everything is reported per group.** An aggregate false-positive rate of 1%
hid a 0.00% / 8.65% split between native and non-native writers in an earlier
configuration. Aggregates are the wrong instrument for finding that.
"""

from __future__ import annotations

import json
import sys
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.model.detector import Detector

BUILD = Path("backend/data/build")
ARTIFACTS = Path("backend/artifacts")
OUT = Path("docs/evaluation")


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson interval — behaves sensibly at 0 successes, unlike the normal
    approximation, which is the case we most often need here."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def load() -> pd.DataFrame:
    style = pd.read_parquet(BUILD / "features_modelfree.parquet")
    token = pd.read_parquet(BUILD / "token_features.parquet")
    return style.merge(token, on="sentence_id")


def bootstrap_auc(y: np.ndarray, p: np.ndarray, groups: np.ndarray, n: int = 500):
    """Resample by essay, not sentence — sentences within one essay share an
    author and are not independent, so resampling them would understate the
    interval."""
    rng = np.random.default_rng(0)
    unique = np.unique(groups)
    scores = []
    for _ in range(n):
        chosen = rng.choice(unique, len(unique), replace=True)
        idx = np.concatenate([np.where(groups == g)[0] for g in chosen])
        if len(np.unique(y[idx])) < 2:
            continue
        scores.append(roc_auc_score(y[idx], p[idx]))
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def main() -> None:
    data = load()
    detector = Detector.load(ARTIFACTS)
    data["p"] = detector.predict_proba(data)

    # The shipped decision rule, not the raw threshold. The detector abstains on
    # sentences too short to carry signal (<8 words, 8.6% of the corpus), so
    # measuring `p >= threshold` alone would describe a system we do not ship.
    data["flagged"] = (data.p >= detector.threshold) & data.reliable

    test = data[data.split == "test"]
    report: dict = {"threshold": detector.threshold, "n_features": len(detector.features)}

    print("=" * 66)
    print("DETECTION — held-out test split")
    print("=" * 66)

    y = (test.origin != "human").astype(int).to_numpy()
    auc = roc_auc_score(y, test.p)
    lo, hi = bootstrap_auc(y, test.p.to_numpy(), test.essay_id.to_numpy())
    print(f"\n  AUROC {auc:.3f}   95% CI [{lo:.3f}, {hi:.3f}]")
    report["auroc"] = {"value": auc, "ci": [lo, hi]}

    print(f"\n  at the operating threshold ({detector.threshold:.3f}):")
    print(f"    {'class':<10}{'n':>6}{'flagged':>10}")
    per_class = {}
    for origin in ["human", "machine", "polished"]:
        subset = test[test.origin == origin]
        rate = subset.flagged.mean()
        per_class[origin] = {"n": len(subset), "rate": float(rate)}
        label = "false positives" if origin == "human" else "caught"
        print(f"    {origin:<10}{len(subset):>6}{rate:>9.1%}  {label}")
    report["sentence_level"] = per_class

    print("\n  by domain (does it hold outside one corpus?):")
    for domain, group in test.groupby("domain"):
        if group.origin.nunique() < 2:
            continue
        yy = (group.origin != "human").astype(int)
        print(f"    {domain:<16} AUROC {roc_auc_score(yy, group.p):.3f}  (n={len(group)})")

    print("\n" + "=" * 66)
    print("ESSAY LEVEL — what the interface actually shows")
    print("=" * 66)
    print("\n  The product highlights passages inside an essay, so what matters")
    print("  is whether an essay contains flags — not whether every sentence does.\n")

    essays = test.groupby(["essay_id", "origin"]).flagged.agg(["size", "sum"]).reset_index()
    print(f"    {'flagged if >=':<16}{'machine':>9}{'polished':>10}{'human':>9}")
    essay_level = {}
    for k in [1, 2, 3]:
        row = {}
        for origin in ["machine", "polished", "human"]:
            subset = essays[essays.origin == origin]
            row[origin] = float((subset["sum"] >= k).mean())
        essay_level[f">={k}"] = row
        print(f"    {k} sentence{'s' if k > 1 else ' ':<6}   "
              f"{row['machine']:>8.0%}{row['polished']:>10.0%}{row['human']:>9.1%}")
    report["essay_level"] = essay_level

    print("\n" + "=" * 66)
    print("FAIRNESS — does it flag second-language writers?")
    print("=" * 66)
    print("\n  On all human essays, not the test split: the test split holds 13")
    print("  native and 17 non-native essays, too few to estimate a rate from.\n")

    human = data[(data.origin == "human") & data.writer.isin(["native", "non_native"])]
    bias = {}
    for writer, group in human.groupby("writer"):
        k, n = int(group.flagged.sum()), len(group)
        lo_w, hi_w = wilson(k, n)
        bias[writer] = {"n": n, "flagged": k, "rate": k / n, "ci": [lo_w, hi_w]}
        print(f"    {writer:<12} {k:>3}/{n:<5} = {k/n:6.2%}   95% CI [{lo_w:.2%}, {hi_w:.2%}]")

    gap = bias["non_native"]["rate"] - bias["native"]["rate"]
    print(f"\n    gap: {gap:+.2%}")
    print("    Before the fairness fix this gap was +8.65% (findings/08, 09).")
    report["fairness"] = {**bias, "gap": gap}

    print("\n" + "=" * 66)
    print("CALIBRATION — do the stated probabilities mean anything?")
    print("=" * 66)
    print("\n  Measured on TEST. Measuring on validation would be meaningless:")
    print("  isotonic regression fits that split almost exactly by construction,")
    print("  and reports a perfect curve that says nothing about new text.\n")

    bins = np.linspace(0, 1, 11)
    binned = test.assign(bin=np.digitize(test.p, bins) - 1)
    curve, errors = [], []
    for b, group in binned.groupby("bin"):
        if len(group) < 20:
            continue
        predicted = group.p.mean()
        actual = (group.origin != "human").mean()
        errors.append(abs(predicted - actual))
        curve.append({"predicted": float(predicted), "actual": float(actual), "n": len(group)})
        print(f"    predicted {predicted:.2f}  actual {actual:.2f}  (n={len(group)})")

    print(f"\n    mean calibration error {np.mean(errors):.3f}")
    report["calibration"] = {"curve": curve, "mean_error": float(np.mean(errors))}

    print("\n" + "=" * 66)
    print("THREE CONFIDENT MISTAKES")
    print("=" * 66)

    failures = []

    worst_fp = test[(test.origin == "human")].nlargest(2, "p")
    worst_fn = test[(test.origin != "human")].nsmallest(2, "p")

    print("\n  --- flagged, but human ---")
    for _, row in worst_fp.iterrows():
        print(f"\n  p={row.p:.3f}  {row.domain} / {row.writer}")
        print(f"  \"{row.text[:160]}\"")
        for e in detector.explain(row, top_k=3):
            print(f"     {e.reading}")
        failures.append({"kind": "false_positive", "p": float(row.p), "text": row.text,
                         "domain": row.domain, "writer": row.writer,
                         "evidence": [e.reading for e in detector.explain(row, top_k=3)]})

    print("\n  --- missed, but machine ---")
    for _, row in worst_fn.iterrows():
        print(f"\n  p={row.p:.3f}  {row.domain} / {row.origin}")
        print(f"  \"{row.text[:160]}\"")
        for e in detector.explain(row, top_k=3):
            print(f"     {e.reading}")
        failures.append({"kind": "false_negative", "p": float(row.p), "text": row.text,
                         "domain": row.domain, "origin": row.origin,
                         "evidence": [e.reading for e in detector.explain(row, top_k=3)]})

    report["failures"] = failures

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(report, indent=2))
    print(f"\n\nwritten to {OUT / 'results.json'}")


if __name__ == "__main__":
    main()
