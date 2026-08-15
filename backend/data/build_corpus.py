"""Assemble the raw Liang et al. release into one labelled essay table.

Every essay carries four labels, and they answer different questions:

  origin      human | machine | polished  — the thing we are detecting
  domain      which corpus it came from, so results can be reported per domain
  writer      native | non_native | unknown — for the bias analysis
  evasive     whether the generation prompt was written to dodge detectors

Splitting happens here, by essay and never by sentence: two sentences from the
same essay in different splits would leak, and every number after that would be
optimistic. The paired TOEFL essays go further — an essay and its polished
version must land in the *same* split, or the model sees the answer in training.
"""

from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass, asdict
from pathlib import Path

import pandas as pd

RAW = Path("datasets/ChatGPT-Detector-Bias/Data_and_Results")
OUT = Path("backend/data/build")

# origin, domain, writer, evasive, pair_key
# pair_key ties a polished essay to the human original it was made from, so the
# pair can be kept together when splitting.
SOURCES = {
    "Human_Data/CollegeEssay_real_70": ("human", "college_essay", "unknown", False, None),
    "Human_Data/CS224N_real_145": ("human", "cs224n", "unknown", False, None),
    "Human_Data/HewlettStudentEssay_real_88": ("human", "hewlett", "native", False, "hewlett"),
    "Human_Data/TOEFL_real_91": ("human", "toefl", "non_native", False, "toefl"),

    "Human_Data/TOEFL_gpt4polished_91": ("polished", "toefl", "non_native", False, "toefl"),
    "Human_Data/HewlettStudentEssay_GPTsimplify_88": ("polished", "hewlett", "native", False, "hewlett"),

    "GPT_Data/CollegeEssay_gpt3_31": ("machine", "college_essay", "n/a", False, None),
    "GPT_Data/CollegeEssay_gpt3PromptEng_31": ("machine", "college_essay", "n/a", True, None),
    "GPT_Data/CS224N_gpt3_145": ("machine", "cs224n", "n/a", False, None),
    "GPT_Data/CS224N_gpt3PromptEng_145": ("machine", "cs224n", "n/a", True, None),
}


@dataclass
class Essay:
    essay_id: str
    text: str
    origin: str
    domain: str
    writer: str
    evasive: bool
    source: str
    pair_id: str | None
    n_words: int


def load_source(rel_path: str) -> list[Essay]:
    origin, domain, writer, evasive, pair_key = SOURCES[rel_path]
    records = json.loads((RAW / rel_path / "data.json").read_text())

    essays = []
    for i, record in enumerate(records):
        text = (record.get("document") or "").strip()
        if not text:
            continue

        # Paired sets are index-aligned: item i of TOEFL_real is the original of
        # item i of TOEFL_gpt4polished. The pair id keeps them in one split.
        pair_id = f"{pair_key}_{i}" if pair_key else None

        essays.append(
            Essay(
                essay_id=f"{rel_path.split('/')[-1]}_{i:04d}",
                text=text,
                origin=origin,
                domain=domain,
                writer=writer,
                evasive=evasive,
                source=rel_path,
                pair_id=pair_id,
                n_words=len(text.split()),
            )
        )
    return essays


def assign_split(essay: Essay) -> str:
    """Deterministic 70/15/15 split, hashed so it is stable across runs.

    Hashing the pair id rather than the essay id where one exists keeps an
    essay and its polished twin together — otherwise the model could train on
    the human original and be tested on the polished version of the same text,
    which is close to being handed the answer.
    """
    key = essay.pair_id or essay.essay_id
    bucket = int(hashlib.sha256(key.encode()).hexdigest(), 16) % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "val"
    return "test"


def main() -> None:
    essays: list[Essay] = []
    for rel_path in SOURCES:
        loaded = load_source(rel_path)
        essays.extend(loaded)
        print(f"  {rel_path:<46} {len(loaded):>4} essays")

    # Deduplicate before splitting. The source data contains repeats — notably
    # one CS224N generation that GPT-3 produced five times identically — and an
    # identical text landing in two splits is leakage. Keeping the first
    # occurrence also stops a repeated essay being weighted five times in
    # training.
    #
    # Paired essays are exempt. TOEFL human essays 45 and 50 are identical in
    # the source, but each has its *own* distinct GPT-4 polished version, so
    # dropping one human original would orphan a polished essay and destroy a
    # human/polished pair — the most valuable comparison in the corpus. Both are
    # kept, and the split hash puts each with its own twin.
    seen: set[str] = set()
    unique: list[Essay] = []
    dropped = 0
    for essay in essays:
        if essay.pair_id is None and essay.text in seen:
            dropped += 1
            continue
        seen.add(essay.text)
        unique.append(essay)

    if dropped:
        print(f"\n  dropped {dropped} duplicate texts (paired essays exempt)")

    frame = pd.DataFrame([asdict(e) for e in unique])
    frame["split"] = [assign_split(e) for e in unique]

    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(OUT / "essays.parquet", index=False)

    print(f"\n{len(frame)} essays -> {OUT / 'essays.parquet'}")
    print("\nby origin and split:")
    print(frame.pivot_table(index="origin", columns="split", values="essay_id",
                            aggfunc="count", fill_value=0))
    print("\nmedian words by origin:")
    print(frame.groupby("origin")["n_words"].median())


if __name__ == "__main__":
    main()
