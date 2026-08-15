"""Split essays into sentences, keeping character offsets.

Offsets matter: the interface highlights sentences inside the original essay, so
every sentence has to map back to an exact span of the text the user pasted.
Re-joining sentences for display would lose the original whitespace and drift.

Very short fragments are kept but flagged. A three-word sentence carries almost
no statistical signal, and pretending otherwise produces confident nonsense —
better to mark it and let the model abstain later.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import spacy

BUILD = Path("backend/data/build")

# Below this, per-sentence statistics are too noisy to trust. Chosen rather than
# tuned: most rhythm and lexical signals need a handful of words before they mean
# anything, and the model abstains on these rather than guessing.
MIN_RELIABLE_WORDS = 8


def main() -> None:
    essays = pd.read_parquet(BUILD / "essays.parquet")
    nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])

    rows = []
    texts = essays["text"].tolist()

    for essay, doc in zip(
        essays.to_dict("records"),
        nlp.pipe(texts, batch_size=64),
    ):
        for position, sent in enumerate(doc.sents):
            text = sent.text.strip()
            if not text:
                continue

            n_words = len(text.split())
            rows.append(
                {
                    "sentence_id": f"{essay['essay_id']}_s{position:03d}",
                    "essay_id": essay["essay_id"],
                    "position": position,
                    "text": text,
                    # Offsets into the original essay, for highlighting.
                    "char_start": sent.start_char,
                    "char_end": sent.end_char,
                    # Token offsets, so the LM scoring pass can slice the
                    # document-level log-probs back to this sentence.
                    "tok_start": sent.start,
                    "tok_end": sent.end,
                    "n_words": n_words,
                    "reliable": n_words >= MIN_RELIABLE_WORDS,
                    # Inherited labels, carried so downstream steps never need
                    # to re-join against the essay table.
                    "origin": essay["origin"],
                    "domain": essay["domain"],
                    "writer": essay["writer"],
                    "evasive": essay["evasive"],
                    "split": essay["split"],
                }
            )

    frame = pd.DataFrame(rows)

    # Sentence count per essay is itself a feature later on.
    frame["n_sentences_in_essay"] = frame.groupby("essay_id")["sentence_id"].transform("count")

    frame.to_parquet(BUILD / "sentences.parquet", index=False)

    print(f"{len(frame)} sentences from {frame.essay_id.nunique()} essays")
    print(f"  -> {BUILD / 'sentences.parquet'}")

    print("\nby origin and split:")
    print(frame.pivot_table(index="origin", columns="split", values="sentence_id",
                            aggfunc="count", fill_value=0))

    unreliable = (~frame["reliable"]).sum()
    print(f"\nshort sentences (<{MIN_RELIABLE_WORDS} words): "
          f"{unreliable} ({unreliable / len(frame):.1%}) — kept but flagged")

    print("\nwords per sentence, by origin:")
    print(frame.groupby("origin")["n_words"].describe()[["mean", "50%", "std"]].round(1))


if __name__ == "__main__":
    main()
