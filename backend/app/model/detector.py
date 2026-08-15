"""The detector: features in, calibrated probability and evidence out.

Deliberately a logistic regression. A gradient-boosted model scores better on
this data and cannot answer "why was this sentence flagged" — and that question
is the product. Here, contribution = coefficient x standardised value, which is
both the model's arithmetic and the explanation shown to the reader. Nothing is
approximated after the fact.

Three decisions are baked in, each measured rather than assumed
(docs/findings/):

  - Three features are excluded because they predict *writer group* among human
    essays at AUROC 0.85-0.92. Keeping them cost non-native writers an 8.65%
    false-positive rate against 0.00% for native writers.
  - Two more are excluded as proxies for document length, which separates the
    classes here for reasons of corpus construction rather than style.
  - The threshold is set at a low false-positive rate on a held-out split, not
    at maximum accuracy. Wrongly clearing a machine essay costs a reader a
    prompt; wrongly flagging a student costs them their application.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Length proxies. Human essays in this corpus are 2-3x longer than machine ones
# — an artefact of how each set was collected. A model using these looks strong
# and has learned nothing about writing. See findings/01 and 05.
LENGTH_PROXIES = ["essay_ttr", "essay_length_range_ratio"]

# Features that identify a writer as non-native rather than as a machine.
# Removing them cut non-native false positives from 8.65% to 0.72%. See
# findings/08 and 09.
GROUP_PREDICTIVE = ["essay_hapax_rate", "binoculars_ratio", "bigram_repeat_rate"]

# Whole-document and neighbourhood statistics. These made the detector far
# better on documents that are entirely human or entirely machine, and useless
# on the case the brief actually names: a paragraph a person wrote and a model
# later polished.
#
# The training corpus contains no mixed documents, so the model learned to read
# the document rather than the sentence — `essay_length_cv` alone carried the
# largest weight of any feature. In a mixed essay the human paragraphs lift
# those statistics and drag every sentence toward "human": the same machine
# sentences went from 44.6% caught in their own document to 5.6% caught when
# embedded in a human one.
#
# Removing them costs accuracy on pure documents and roughly triples detection
# on mixed ones. See findings/14.
DOCUMENT_CONTEXT = [
    "essay_length_cv", "essay_smoothness", "essay_discourse_rate",
    "essay_informal_rate", "opening_diversity",
    "local_length_cv", "local_smoothness", "length_z_in_essay",
    "neighbour_length_ratio",
]

EXCLUDED = LENGTH_PROXIES + GROUP_PREDICTIVE + DOCUMENT_CONTEXT

# Columns carried alongside the features for labelling and reporting.
METADATA = [
    "sentence_id", "essay_id", "position", "text", "n_words", "reliable",
    "origin", "domain", "writer", "evasive", "split",
]

# Token counts are length in disguise, same as the proxies above.
TOKEN_COUNTS = ["gpt2_n_tokens", "distil_n_tokens"]

# Percentile of human scores used as the operating point.
#
# Without document context the scores are less separated, so the same
# percentile catches less. 99 rather than 97 or 98 is a deliberate choice of
# fairness over recall: it holds non-native false positives at 0.54% where 97
# would raise them to 3.06%, at the cost of catching 12% of machine sentences
# in mixed documents rather than 28%.
#
# The reasoning is the same as everywhere else here — this tool produces
# evidence for a reader, so a missed sentence costs a prompt to look closer
# while a false positive puts a student under suspicion for how they write.
THRESHOLD_PERCENTILE = 99

# Band boundaries, set from what the scores are measured to mean rather than
# picked for roundness. On the held-out test split:
#
#   below 0.10   3% machine     — safe to call the writer's own
#   0.10 - 0.50  16-37% machine — genuinely ambiguous
#   0.50 - 0.86  57-82% machine — leaning machine, and worth a reader's eye
#   above 0.86   96% machine    — flagged
#
# Collapsing the middle two into one "uncertain" band threw away most of the
# result: a sentence at 0.80 is four times more likely to be machine-written
# than one at 0.15, and the interface showed them identically. On a mixed essay
# that made a working detector look like it had found nothing.
LIKELY_HUMAN_MAX = 0.10
LEANING_MACHINE_MIN = 0.50


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """Every column that is a usable feature, in a stable order."""
    return sorted(
        c for c in frame.columns
        if c not in METADATA and c not in EXCLUDED and c not in TOKEN_COUNTS
        and c != "y" and pd.api.types.is_numeric_dtype(frame[c])
    )


@dataclass
class Evidence:
    """One signal's contribution to a sentence's verdict."""

    signal: str
    value: float
    z_score: float          # how unusual, against the human reference
    contribution: float     # signed push toward machine (+) or human (-)
    reading: str            # the same thing in English


@dataclass
class SentenceVerdict:
    sentence_id: str
    probability: float
    # "likely_human" | "uncertain" | "leaning_machine" | "likely_machine"
    band: str
    flagged: bool
    evidence: list[Evidence]


# Plain-English names. The reader sees these, not the column names.
SIGNAL_NAMES = {
    "essay_length_cv": "variation in sentence length",
    "essay_smoothness": "evenness of sentence rhythm",
    "local_length_cv": "sentence-length variation nearby",
    "local_smoothness": "rhythm evenness nearby",
    "essay_informal_rate": "informal wording",
    "informal_marker_rate": "informal wording in this sentence",
    "essay_discourse_rate": "connective phrases (however, moreover)",
    "discourse_marker_rate": "connective phrases in this sentence",
    "first_person_rate": "first-person pronouns",
    "mean_word_length": "average word length",
    "long_word_rate": "proportion of long words",
    "opening_diversity": "variety of sentence openings",
    "type_token_ratio": "vocabulary variety in this sentence",
    "repeat_rate": "repeated words in this sentence",
    "function_word_rate": "function-word density",
    "contraction_rate": "contractions",
    "clause_density": "clause breaks",
    "conjunction_rate": "conjunctions",
    "word_length_cv": "variation in word length",
    "length_z_in_essay": "this sentence's length against the essay",
    "neighbour_length_ratio": "length against the previous sentence",
    "gpt2_mean_logprob": "how predictable the wording is",
    "gpt2_logprob_sd": "how evenly predictable the wording is",
    "gpt2_min_logprob": "the most surprising word choice",
    "gpt2_median_rank": "typicality of word choices",
    "gpt2_top1_rate": "how often the most obvious word was used",
    "gpt2_top10_rate": "how often a very common word was used",
    "gpt2_mean_entropy": "how constrained the wording is",
    "gpt2_entropy_sd": "variation in how constrained the wording is",
    "distil_mean_logprob": "predictability (second model)",
    "distil_logprob_sd": "evenness of predictability (second model)",
    "distil_min_logprob": "most surprising word (second model)",
    "distil_median_rank": "typicality of word choices (second model)",
    "distil_top1_rate": "obvious word choices (second model)",
    "distil_top10_rate": "common word choices (second model)",
    "distil_mean_entropy": "constraint on wording (second model)",
    "distil_entropy_sd": "variation in constraint (second model)",
    "essay_hapax_rate": "words used only once",
    "bigram_repeat_rate": "repeated two-word constructions",
    "binoculars_ratio": "predictability ratio between two models",
}


def describe(signal: str, z: float) -> str:
    """Turn a z-score into something a reader can argue with."""
    name = SIGNAL_NAMES.get(signal, signal.replace("_", " "))
    direction = "above" if z > 0 else "below"
    magnitude = abs(z)

    if magnitude < 1:
        strength = "slightly"
    elif magnitude < 2:
        strength = "noticeably"
    else:
        strength = "far"

    return f"{name} is {strength} {direction} typical for student essays ({z:+.1f}σ)"


class Detector:
    """Fits, calibrates, thresholds and explains."""

    def __init__(self, features: list[str] | None = None):
        self.features = features
        self.pipeline: Pipeline | None = None
        self.calibrated: CalibratedClassifierCV | None = None
        self.threshold: float = 0.5
        self.reference_mean: pd.Series | None = None
        self.reference_sd: pd.Series | None = None

    def fit(self, train: pd.DataFrame, validation: pd.DataFrame) -> "Detector":
        if self.features is None:
            self.features = feature_columns(train)

        y_train = (train["origin"] != "human").astype(int)

        # The reference distribution is fitted on human essays only. Including
        # machine text would fold the thing we are detecting into the definition
        # of "normal" and quietly weaken every z-score.
        human = train[train["origin"] == "human"]
        self.reference_mean = human[self.features].mean()
        self.reference_sd = human[self.features].std().replace(0, 1.0)

        self.pipeline = Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=3000, C=1.0)),
        ])
        self.pipeline.fit(train[self.features], y_train)

        # Calibrate on validation so the stated probabilities mean something.
        # An uncalibrated logistic regression is confident in ways it has not
        # earned, and the interface reports confidence to a reader.
        #
        # FrozenEstimator keeps the fitted pipeline fixed while the calibrator
        # learns on top of it — the current form of what used to be
        # CalibratedClassifierCV(cv="prefit").
        y_val = (validation["origin"] != "human").astype(int)
        self.calibrated = CalibratedClassifierCV(
            FrozenEstimator(self.pipeline), method="isotonic"
        )
        self.calibrated.fit(validation[self.features], y_val)

        # Threshold from the validation split, never from the data we later
        # report against.
        human_scores = self.predict_proba(validation[validation["origin"] == "human"])
        self.threshold = float(np.percentile(human_scores, THRESHOLD_PERCENTILE))

        return self

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return self.calibrated.predict_proba(frame[self.features])[:, 1]

    def explain(self, row: pd.Series, top_k: int = 4) -> list[Evidence]:
        """The signals that drove this sentence's score, largest first.

        Contribution is coefficient x standardised value — the model's own
        arithmetic, not a post-hoc approximation of it.
        """
        scaler = self.pipeline.named_steps["scale"]
        model = self.pipeline.named_steps["model"]

        # As a one-row frame, not a bare array: the scaler was fitted with
        # feature names and warns if handed anonymous columns.
        values = row[self.features].astype(float).to_frame().T
        standardised = scaler.transform(values)[0]
        contributions = standardised * model.coef_[0]

        # z-scores against human writing, which is what the reader is told
        z_scores = (
            (row[self.features].astype(float) - self.reference_mean) / self.reference_sd
        )

        order = np.argsort(-np.abs(contributions))[:top_k]
        return [
            Evidence(
                signal=self.features[i],
                value=float(row[self.features[i]]),
                z_score=float(z_scores.iloc[i]),
                contribution=float(contributions[i]),
                reading=describe(self.features[i], float(z_scores.iloc[i])),
            )
            for i in order
        ]

    def verdicts(self, frame: pd.DataFrame) -> list[SentenceVerdict]:
        probabilities = self.predict_proba(frame)

        results = []
        for (_, row), probability in zip(frame.iterrows(), probabilities):
            # Short sentences carry too little signal to stand behind.
            if not row.get("reliable", True):
                band = "uncertain"
            elif probability >= self.threshold:
                band = "likely_machine"
            elif probability >= LEANING_MACHINE_MIN:
                band = "leaning_machine"
            elif probability <= LIKELY_HUMAN_MAX:
                band = "likely_human"
            else:
                band = "uncertain"

            results.append(
                SentenceVerdict(
                    sentence_id=row["sentence_id"],
                    probability=float(probability),
                    band=band,
                    flagged=band == "likely_machine",
                            evidence=self.explain(row) if band != "likely_human" else [],
                )
            )
        return results

    def save(self, directory: Path) -> None:
        import joblib

        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "pipeline": self.pipeline,
                "calibrated": self.calibrated,
                "features": self.features,
                "threshold": self.threshold,
                "reference_mean": self.reference_mean,
                "reference_sd": self.reference_sd,
            },
            directory / "detector.joblib",
        )
        (directory / "detector_meta.json").write_text(
            json.dumps(
                {
                    "n_features": len(self.features),
                    "threshold": self.threshold,
                    "threshold_percentile": THRESHOLD_PERCENTILE,
                    "excluded_features": EXCLUDED,
                    "features": self.features,
                },
                indent=2,
            )
        )

    @classmethod
    def load(cls, directory: Path) -> "Detector":
        import joblib

        state = joblib.load(directory / "detector.joblib")
        detector = cls(features=state["features"])
        detector.pipeline = state["pipeline"]
        detector.calibrated = state["calibrated"]
        detector.threshold = state["threshold"]
        detector.reference_mean = state["reference_mean"]
        detector.reference_sd = state["reference_sd"]
        return detector
