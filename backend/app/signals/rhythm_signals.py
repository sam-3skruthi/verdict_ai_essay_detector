"""Family B — rhythm.

The brief's phrasing: machine prose "is smoother than it should be, its sentence
rhythms are more even". These signals measure that evenness directly, with no
language model involved.

Two kinds of measurement live here, and the distinction matters:

**Sentence-internal** — punctuation and clause structure within one sentence.
Available for any sentence in isolation.

**Context-relative** — how this sentence compares to its neighbours. A
20-word sentence means nothing alone; a 20-word sentence sitting among other
20-word sentences means a great deal. These are the signals that actually carry
the "rhythm" idea, since rhythm is a property of a sequence, not a unit.

Deliberately absent: raw essay length. It separates the classes at AUROC 0.860
on our corpus, but only because the human and machine sets were collected
separately and differ in length — see docs/findings/01-length-confound.md.
Using it would look like performance and be an artefact.
"""

from __future__ import annotations

import re

import numpy as np

# Marks that break a sentence into clauses. Sentence-ending punctuation is
# excluded: it is a property of the split, not of the writing.
CLAUSE_MARKS = re.compile(r"[,;:—–]|\s-\s")

# Coordinating and subordinating conjunctions, as a rough proxy for clause
# joining without a full parse.
CONJUNCTIONS = {
    "and", "but", "or", "nor", "yet", "so",
    "because", "although", "though", "while", "whereas", "since",
    "unless", "until", "whether", "if", "when", "where", "after", "before",
}


def sentence_rhythm(text: str) -> dict[str, float]:
    """Rhythm signals computable from one sentence alone."""
    words = text.split()
    n_words = len(words)

    if n_words == 0:
        return {
            "clause_density": 0.0,
            "conjunction_rate": 0.0,
            "mean_word_length": 0.0,
            "word_length_cv": 0.0,
            "long_word_rate": 0.0,
        }

    clause_breaks = len(CLAUSE_MARKS.findall(text))

    lowered = [w.strip(".,;:!?\"'()").lower() for w in words]
    conjunctions = sum(1 for w in lowered if w in CONJUNCTIONS)

    word_lengths = np.array([len(w) for w in lowered if w])
    mean_len = float(word_lengths.mean()) if word_lengths.size else 0.0
    # Coefficient of variation, not standard deviation: it is scale-free, so a
    # sentence of long words is not automatically "more varied".
    len_cv = float(word_lengths.std() / mean_len) if mean_len > 0 else 0.0

    return {
        # Clause breaks per word — how subdivided the sentence is.
        "clause_density": clause_breaks / n_words,
        "conjunction_rate": conjunctions / n_words,
        "mean_word_length": mean_len,
        "word_length_cv": len_cv,
        # Long words are a weak register signal; kept because it costs nothing
        # and is not tied to any particular vocabulary.
        "long_word_rate": float((word_lengths >= 7).mean()) if word_lengths.size else 0.0,
    }


def context_rhythm(
    sentence_lengths: list[int], position: int, window: int = 5
) -> dict[str, float]:
    """Rhythm signals that only exist relative to neighbouring sentences.

    `window` is the number of sentences either side to compare against. Five is
    a compromise: wide enough that the statistics are not dominated by one
    neighbour, narrow enough to notice a single polished paragraph inside an
    otherwise human essay — which is the case the brief calls realistic.
    """
    lengths = np.array(sentence_lengths, dtype=float)
    n = len(lengths)

    if n < 2:
        return {
            "local_length_cv": 0.0,
            "length_z_in_essay": 0.0,
            "neighbour_length_ratio": 1.0,
            "local_smoothness": 0.0,
        }

    low = max(0, position - window)
    high = min(n, position + window + 1)
    local = lengths[low:high]

    local_mean = float(local.mean())
    local_cv = float(local.std() / local_mean) if local_mean > 0 else 0.0

    essay_mean = float(lengths.mean())
    essay_sd = float(lengths.std())
    length_z = (lengths[position] - essay_mean) / essay_sd if essay_sd > 0 else 0.0

    # How this sentence compares to the one before it. Human writing swings
    # between short and long; generated text tends to hold a steady width.
    if position > 0 and lengths[position - 1] > 0:
        neighbour_ratio = float(lengths[position] / lengths[position - 1])
    else:
        neighbour_ratio = 1.0

    # Mean absolute step between consecutive lengths in the window, normalised.
    # Low means the sequence glides; high means it lurches.
    if len(local) > 1 and local_mean > 0:
        smoothness = float(np.abs(np.diff(local)).mean() / local_mean)
    else:
        smoothness = 0.0

    return {
        "local_length_cv": local_cv,
        "length_z_in_essay": float(length_z),
        "neighbour_length_ratio": neighbour_ratio,
        "local_smoothness": smoothness,
    }


def essay_rhythm(sentence_lengths: list[int]) -> dict[str, float]:
    """Whole-essay rhythm, attached to every sentence in that essay.

    Sentence-level judgements benefit from knowing what the surrounding document
    looks like: a uniform sentence inside a uniform essay is more suspicious than
    the same sentence inside a varied one.
    """
    lengths = np.array(sentence_lengths, dtype=float)

    if len(lengths) < 2:
        return {"essay_length_cv": 0.0, "essay_smoothness": 0.0, "essay_length_range_ratio": 0.0}

    mean = float(lengths.mean())
    if mean <= 0:
        return {"essay_length_cv": 0.0, "essay_smoothness": 0.0, "essay_length_range_ratio": 0.0}

    return {
        # The headline signal: human 0.447, machine 0.257 on our corpus.
        "essay_length_cv": float(lengths.std() / mean),
        "essay_smoothness": float(np.abs(np.diff(lengths)).mean() / mean),
        # Spread between shortest and longest, relative to the mean. A ratio, so
        # it is not the length confound in disguise.
        "essay_length_range_ratio": float((lengths.max() - lengths.min()) / mean),
    }


RHYTHM_FEATURES = [
    "clause_density",
    "conjunction_rate",
    "mean_word_length",
    "word_length_cv",
    "long_word_rate",
    "local_length_cv",
    "length_z_in_essay",
    "neighbour_length_ratio",
    "local_smoothness",
    "essay_length_cv",
    "essay_smoothness",
    "essay_length_range_ratio",
]
