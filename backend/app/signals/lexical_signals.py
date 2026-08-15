"""Family C — lexical and constructional.

The brief: machine prose "repeats a narrower set of constructions than people
do". These signals measure that repetition.

The constraint shaping this file: our tf-idf baseline scored AUROC 0.904
in-domain and collapsed to 0.51 across domains, because it had learned topic
vocabulary rather than style (docs/findings/03-baselines.md). So **no signal
here may key on content words**. Everything below measures either

  - a closed class — function words, discourse markers — which carries style
    without carrying subject matter, or
  - a structural property — repetition, diversity, openings — which is
    independent of what the text is about.

That is a real constraint, not caution: a feature counting how often "climate"
appears would work beautifully on our corpus and fail on any essay about
anything else.
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np

WORD = re.compile(r"[a-z']+")

# Explicit connectives. Generated prose leans on these to signal structure;
# students use them more sparingly and less uniformly. A closed class, so it
# does not encode topic.
DISCOURSE_MARKERS = {
    "moreover", "furthermore", "additionally", "consequently", "therefore",
    "thus", "hence", "nevertheless", "nonetheless", "however", "although",
    "overall", "ultimately", "notably", "significantly", "importantly",
    "specifically", "particularly", "essentially", "fundamentally",
    "firstly", "secondly", "thirdly", "finally", "conversely", "similarly",
    "indeed", "accordingly", "subsequently",
}

# Informal markers. The opposite tell: these show up in human writing and are
# largely absent from polished generated text.
INFORMAL_MARKERS = {
    "really", "just", "very", "pretty", "kind", "sort", "maybe", "probably",
    "actually", "basically", "honestly", "anyway", "stuff", "things", "lot",
    "got", "gonna", "okay", "ok", "yeah", "so",
}

# Function words: the classic authorship-attribution feature set. Frequencies
# are stylistic rather than topical, which is exactly what survives a domain
# change.
FUNCTION_WORDS = {
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "with", "by",
    "from", "as", "that", "this", "these", "those", "it", "its", "is", "are",
    "was", "were", "be", "been", "being", "have", "has", "had", "do", "does",
    "did", "will", "would", "can", "could", "should", "may", "might", "must",
    "not", "no", "and", "but", "or", "if", "than", "then", "there", "here",
}

PRONOUNS_FIRST = {"i", "me", "my", "mine", "myself", "we", "us", "our", "ours"}


def _words(text: str) -> list[str]:
    return WORD.findall(text.lower())


def lexical_signals(text: str) -> dict[str, float]:
    """Signals from a single sentence."""
    words = _words(text)
    n = len(words)

    if n == 0:
        return {k: 0.0 for k in SENTENCE_LEXICAL_FEATURES}

    counts = Counter(words)

    return {
        # Vocabulary richness within the sentence. Unreliable on short text,
        # which is why the corpus flags short sentences as unreliable.
        "type_token_ratio": len(counts) / n,
        # Words used more than once inside one sentence — local repetition.
        "repeat_rate": sum(c - 1 for c in counts.values()) / n,
        "discourse_marker_rate": sum(1 for w in words if w in DISCOURSE_MARKERS) / n,
        "informal_marker_rate": sum(1 for w in words if w in INFORMAL_MARKERS) / n,
        "function_word_rate": sum(1 for w in words if w in FUNCTION_WORDS) / n,
        "first_person_rate": sum(1 for w in words if w in PRONOUNS_FIRST) / n,
        # Contractions are a register signal that survives topic change.
        "contraction_rate": text.count("'") / n,
    }


def essay_lexical_signals(sentences: list[str]) -> dict[str, float]:
    """Signals that need the whole essay, attached to each of its sentences.

    Constructional repetition is invisible within one sentence — it is precisely
    a property of how sentences relate to each other.
    """
    if not sentences:
        return {k: 0.0 for k in ESSAY_LEXICAL_FEATURES}

    all_words = [w for s in sentences for w in _words(s)]
    if not all_words:
        return {k: 0.0 for k in ESSAY_LEXICAL_FEATURES}

    counts = Counter(all_words)
    n = len(all_words)

    # How often sentences begin the same way. Generated text reuses a small set
    # of openings; this catches that without touching content.
    openings = []
    for s in sentences:
        w = _words(s)
        if w:
            openings.append(w[0])
    opening_diversity = len(set(openings)) / len(openings) if openings else 0.0

    # Bigram repetition across the essay: recurring two-word constructions,
    # which is the brief's "narrower set of constructions" made countable.
    bigrams = list(zip(all_words, all_words[1:]))
    bigram_counts = Counter(bigrams)
    repeated_bigrams = sum(c - 1 for c in bigram_counts.values())
    bigram_repeat_rate = repeated_bigrams / len(bigrams) if bigrams else 0.0

    # Hapax rate — words used exactly once. High means a writer reaching for
    # varied vocabulary; low means circling the same words.
    hapax_rate = sum(1 for c in counts.values() if c == 1) / len(counts)

    return {
        "essay_ttr": len(counts) / n,
        "essay_hapax_rate": hapax_rate,
        "opening_diversity": opening_diversity,
        "bigram_repeat_rate": bigram_repeat_rate,
        "essay_discourse_rate": sum(1 for w in all_words if w in DISCOURSE_MARKERS) / n,
        "essay_informal_rate": sum(1 for w in all_words if w in INFORMAL_MARKERS) / n,
    }


SENTENCE_LEXICAL_FEATURES = [
    "type_token_ratio",
    "repeat_rate",
    "discourse_marker_rate",
    "informal_marker_rate",
    "function_word_rate",
    "first_person_rate",
    "contraction_rate",
]

ESSAY_LEXICAL_FEATURES = [
    "essay_ttr",
    "essay_hapax_rate",
    "opening_diversity",
    "bigram_repeat_rate",
    "essay_discourse_rate",
    "essay_informal_rate",
]

LEXICAL_FEATURES = SENTENCE_LEXICAL_FEATURES + ESSAY_LEXICAL_FEATURES
