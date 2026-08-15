# Finding 14 — the detector failed on the case the brief actually names

Found by testing the finished application on a deliberately mixed essay: three paragraphs
written in a human register, two in a machine one.

**It flagged nothing.** Zero passages, zero of twenty sentences, seventeen "too close to
call" — on an essay containing a sentence with connective phrases at +4.1σ and long words at
+2.1σ.

## The cause

The brief names the realistic case explicitly: *"a paragraph a person wrote and a model
later polished."* Our training corpus contains no such documents. Every essay in it is
wholly human or wholly machine.

So the model learned to read the **document**, not the sentence. `essay_length_cv` — a
whole-essay statistic — carried the largest weight of any feature (−2.97), and document-level
features held 32% of the total.

In a mixed essay the human paragraphs lift those statistics and drag every sentence toward
"human". Measured on the same machine sentences, scored two ways:

| | Caught |
| --- | --- |
| In their own document | **44.6%** |
| Embedded in a human essay | **5.6%** |

Tracing one example, every context feature moved the wrong way when the text was embedded:

| Feature | Alone | Embedded | Shift |
| --- | --- | --- | --- |
| `essay_length_cv` | 0.273 | 0.461 | +0.188 |
| `local_length_cv` | 0.273 | 0.426 | +0.153 |
| `length_z_in_essay` | 0.000 | 0.196 | +0.196 |
| `essay_smoothness` | 0.357 | 0.481 | +0.124 |

Mean score fell from **0.942 to 0.228** against a threshold of 0.943.

This is the failure that matters most, and every aggregate metric hid it. AUROC 0.955 was
measured on pure documents, which is not what the tool is for.

## The fix

All nine document-context features removed — four whole-essay statistics, four neighbourhood
statistics, and `opening_diversity`. The model now uses **28 sentence-local features**.

The property this buys is stronger than a better number: **a sentence's score no longer
depends on what surrounds it.** The failure is not reduced, it is structurally impossible.

## What it cost, honestly

| | Before | After |
| --- | --- | --- |
| AUROC (pure documents) | 0.955 | **0.883** |
| Machine sentences caught | 42.5% | 38.2% |
| **Machine essays with ≥1 flag** | 80% | **93%** |
| Polished essays with ≥1 flag | 70% | 57% |
| Human sentences wrongly flagged | 0.93% | 0.93% |
| Non-native writers wrongly flagged | 1.08% | **1.26%** |
| Native writers wrongly flagged | 0.00% | 0.57% |

AUROC dropped 0.07. That number was measuring the wrong thing: separating whole human
documents from whole machine ones, which is not a task anyone has.

Machine essays are now caught *more* often at the essay level (93% against 80%). Polished
essays are caught less (57% against 70%) — the polished class is short TOEFL responses where
document statistics were doing real work, and losing them hurts there.

## The threshold choice

Removing document context leaves scores less separated, so the operating point mattered more
than before:

| Percentile | Mixed detection | Non-native FPR | Native FPR |
| --- | --- | --- | --- |
| 97 | 27.9% | 3.06% | 0.57% |
| 98 | 22.7% | 1.44% | 0.43% |
| **99 (shipped)** | **12.0%** | **0.54%** | **0.14%** |
| 99.5 | 10.5% | 0.36% | 0.09% |

99 was chosen deliberately over the higher-recall options. The reasoning is the same one that
has governed every decision here: a missed sentence costs a reader a prompt to look closer,
while a false positive puts a student under suspicion for how they write. Catching 12% of
machine sentences in a mixed document, with evidence attached, is more useful than catching
28% while wrongly flagging one non-native writer in thirty.

## Why this was found so late

The evaluation measured what the corpus contained rather than what the tool would meet.
Every number was computed on whole-human or whole-machine documents, so the failure mode was
invisible to all of them — AUROC, per-domain breakdowns, calibration, the bias analysis.

It surfaced only from pasting a realistic essay into the finished interface. The general
lesson is uncomfortable and worth stating: **a test set drawn from the same construction as
the training set cannot tell you that the training set was the wrong shape.**

---

## Addendum — the detector was working; the interface was discarding the result

Re-testing the fixed model on the same mixed essay still showed almost nothing marked. The
cause was not detection.

Machine sentences were being scored correctly and then displayed as "too close to call",
because the interface collapsed everything between 0.10 and the threshold into a single
`uncertain` band. Measured on the held-out split, that band was not uniform at all:

| Score | Actually machine |
| --- | --- |
| 0.10 – 0.30 | 15.6% |
| 0.30 – 0.50 | 36.5% |
| 0.50 – 0.65 | 57.1% |
| 0.65 – 0.75 | 67.2% |
| **0.75 – 0.86** | **82.0%** |

A sentence at 0.80 is more than five times as likely to be machine-written as one at 0.15,
and both were rendered identically. **63% of all machine sentences sat in that band** — found,
ranked correctly, and then shown as a shrug.

### Four bands, each stating what it is measured to contain

| Band | Share of test | Actually machine |
| --- | --- | --- |
| Unmarked | 21.3% | 2.7% |
| Queried | 42.9% | 23.7% |
| **Leaning machine** | 23.4% | **68.8%** |
| Marked | 12.3% | 95.3% |

`leaning_machine` is drawn with a dashed rule rather than a solid one — a real mark, not a
settled verdict. The margin note says what it means in plain terms: *sentences scoring this
high are machine-written about four times in five.*

### Effect

On machine and polished sentences, **72.2% now carry a visible mark** (30.4% marked, 41.7%
leaning), against 30.4% before. Human sentences carry one 12.9% of the time — higher than
the flagged-only rate, which is the honest cost of surfacing the middle, and the reason the
weaker mark is visually distinct rather than merged into the strong one.

No threshold moved and no feature changed. The fairness properties are exactly as measured
in the section above; this was entirely a reporting decision.

### The lesson

Choosing a strict operating point for good reasons and then hiding everything below it
produces a tool that looks broken. The fix was not to loosen the threshold — that would have
traded away the fairness this project spent most of its effort on — but to stop throwing
away the ranking the model had already produced.
