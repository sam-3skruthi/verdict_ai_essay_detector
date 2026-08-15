# Finding 10 — evaluation

Full results for the shipped configuration: 37 features, threshold 0.943 set on the
validation split.

## Detection, held-out test split

**AUROC 0.955, 95% CI [0.917, 0.982]** (bootstrapped by essay — sentences within one essay
share an author and are not independent).

At the operating threshold:

| Class | n | Flagged |
| --- | --- | --- |
| Human | 856 | **1.1%** (false positives) |
| Machine | 346 | 42.5% caught |
| Polished | 193 | 48.2% caught |

By domain, to check it is not one corpus carrying the result:

| Domain | AUROC |
| --- | --- |
| Hewlett (US 8th grade) | 0.990 |
| TOEFL | 0.950 |
| College essays | 0.927 |
| CS224N | 0.897 |

## Essay level — what the interface actually shows

Sentence recall of 42% reads badly, but the product highlights passages inside an essay
someone is already reading. The question is whether an essay contains flags:

| Flagged if it contains | Machine | Polished | Human (false) |
| --- | --- | --- | --- |
| ≥ 1 sentence | **80%** | **73%** | 6.7% |
| ≥ 2 sentences | 69% | 57% | 5.0% |
| ≥ 3 sentences | 54% | 47% | 1.7% |

**80% of machine essays and 73% of polished essays contain at least one flagged sentence.**
Both numbers belong in the report — quoting only sentence recall understates the tool,
quoting only essay recall overstates it.

## Fairness

On all human essays (the test split holds 13 native and 17 non-native — too few to estimate
a rate from; see findings/02):

| Group | Flagged | Rate | 95% CI |
| --- | --- | --- | --- |
| Native | 0 / 2,107 | **0.00%** | [0.00%, 0.18%] |
| Non-native | 6 / 555 | **1.08%** | [0.50%, 2.34%] |

Gap **+1.08%**, down from +8.65% before the fix. Not zero, and the interval reaches 2.34%.
Stated in the README and shown in the product rather than buried.

## Calibration

Mean calibration error **0.049** on the test split.

Worth recording how this was nearly reported wrongly: the first version measured calibration
on the validation split — the same data the isotonic calibrator was fitted on. It returned a
*perfect* curve, predicted matching actual to four decimal places at every bin. That is not a
result, it is the definition of isotonic regression. Measured on held-out test the honest
error is 0.049, which is decent but not perfect.

Any calibration curve that looks flawless should be checked for this.

## Three confident mistakes

### 1 & 2. Two human CS224N sentences flagged at p = 1.000

> "In this project, we are training and testing QA models on SQuAD 2.0, a large dataset
> containing human-labelled question-answer pairings…"

> "Our initial experiments, which added character embeddings and a coattention layer to the
> baseline model, yielded mixed results."

Evidence: sentence-length variation −2.1σ, connective phrases **+4.5σ**, rhythm evenness
−2.1σ.

**Why:** these are *technical reports*, not essays. Academic writing is deliberately uniform
— even sentence lengths, heavy use of "however" and "moreover", consistent register. Every
property we treat as evidence of machine authorship is also a property of good formal
academic prose.

The detector is not wrong about the text; it is wrong about what the text is. Our reference
distribution is built from student essays, and a lab report is out of that distribution.
This is a domain limitation, and the honest response is to state that the tool is for
admissions essays and will misfire on technical writing.

### 3. Machine sentences missed at p = 0.003

> "I never thought much about it - it was just our way of life."

> "'This is from some of the teachers at the school,' she said."

Evidence: predictability +1.5σ, most surprising word choice +1.3σ — the signals are pointing
the *right* way, just not far enough.

**Why:** short, conversational, containing dialogue. There is almost nothing to measure. A
twelve-word sentence has no meaningful rhythm, no vocabulary breadth, no room for
constructional repetition to show. Roughly 8.6% of the corpus is under eight words, and
these sit at the bottom of that.

This is a floor, not a bug. A single short sentence carries too little information to
attribute, and the right response is to abstain — which the `reliable` flag already does at
the interface layer, marking such sentences uncertain rather than clearing them.

## What these failures have in common

Both are the same failure: **the detector measures how writing differs from typical student
essays.** When the text is not a student essay (a lab report) or when there is too little of
it (a one-line quotation), that comparison is meaningless.

Which points at the honest framing for the whole tool: it is an instrument for a specific
distribution, not a universal machine-text detector. Every published detector has this
property; most do not say so.
