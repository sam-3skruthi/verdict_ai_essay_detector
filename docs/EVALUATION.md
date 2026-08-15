# Evaluation

Everything here is measured on data the model was not fitted on, except where stated. The
numbers that reflect badly are in the same tables as the ones that do not.

---

## Detection

Held-out test split: 1,395 sentences across 144 essays, none of which appear in training.

**AUROC 0.883, 95% CI [0.852, 0.913]** — bootstrapped by essay rather than sentence, since
sentences within an essay share an author and are not independent.

At the operating threshold (0.859, set on the validation split):

| Class | n | Flagged |
| --- | --- | --- |
| Human | 856 | **0.93%** — false positives |
| Machine | 346 | 38.2% |
| Machine-polished | 193 | 16.6% |

By domain, to check the result is not carried by one corpus:

| Domain | AUROC |
| --- | --- |
| Hewlett (US 8th grade) | 0.881 |
| CS224N | 0.877 |
| College admissions essays | 0.834 |
| TOEFL | 0.833 |

### Essay level, which is what the interface shows

The product highlights passages inside an essay someone is already reading. Whether every
sentence is caught matters less than whether the essay carries a visible mark.

| Flagged if it contains | Machine | Polished | Human |
| --- | --- | --- | --- |
| ≥ 1 sentence | **93%** | 57% | 13.3% |
| ≥ 2 sentences | 70% | 27% | 0.0% |
| ≥ 3 sentences | 46% | 10% | 0.0% |

Both figures belong in the report. Quoting only sentence recall understates the tool;
quoting only essay recall overstates it.

Polished essays are the weakest class, at 57%. They are also the hardest and the most
realistic — short TOEFL responses with a model's edit applied over a person's structure.

## Calibration

Mean calibration error **0.057**, measured on the test split.

An earlier version measured this on validation — the split the isotonic calibrator was
fitted on — and reported a *perfect* curve, predicted matching actual to four decimal places
at every bin. That is not a result, it is the definition of isotonic regression. Any
calibration curve that looks flawless should be checked for this.

## Fairness

Detectors of this kind habitually flag people who learned English as a second language. Ours
did, badly, and we found it by looking.

Measured on all 179 human essays rather than the test split: the test split holds 13 native
and 17 non-native essays, and a false-positive rate estimated from that has a confidence
interval spanning tens of points.

| Group | Flagged | Rate | 95% CI |
| --- | --- | --- | --- |
| Native English | 12 / 2,107 | **0.57%** | [0.33%, 0.99%] |
| Second language | 7 / 555 | **1.26%** | [0.61%, 2.58%] |

**The gap is +0.69 points. It was +8.65.**

### What was wrong

An earlier configuration produced a 1% aggregate false-positive rate that decomposed into
**0.00% for native writers and 8.65% for non-native writers**. Every false positive in the
corpus fell on one group, and the aggregate metric hid it completely.

Three features were responsible. Each predicts *writer group* among human essays at AUROC
0.85–0.92:

| Feature | Predicts writer group | What it measures |
| --- | --- | --- |
| `essay_hapax_rate` | 0.916 | Words used once — vocabulary breadth |
| `binoculars_ratio` | 0.857 | Predictability |
| `bigram_repeat_rate` | 0.852 | Repeated constructions |

None is broken. Each measures something real that happens to correlate with writing in a
second language: non-native prose is more predictable, uses a narrower vocabulary, and
reuses constructions — for reasons that have nothing to do with machines. Removing raw
perplexity alone did not help, because the bias travelled through these correlated features
instead.

### What was rejected

**Per-group thresholds.** Applying a different bar to non-native writers requires inferring
who they are from their prose — building the demographic classifier the whole problem is
about.

### What it cost

Removing them cut the disparity twelve-fold and lowered detection. That trade was
deliberate: a missed sentence costs a reader a prompt to look closer, while a false positive
puts a student under suspicion for how they write.

The residual 1.26% is not zero and the interval reaches 2.58%. It is printed in the
application, not only here.

## Three confident mistakes

### 1 & 2 — fragments flagged at p = 0.938

> "Abstract:"

> "\u201cBiogeochemical."

Evidence: average word length **+11.7σ**, long words **+5.5σ**, constrained wording +4.0σ.

**Why:** these are not sentences. They are a section header and a truncated quotation that
the segmenter treated as sentences. A two-word fragment made entirely of long technical
words is, by every measurement we take, maximally unlike student prose.

The detector is not wrong about the text; it is wrong about what the text is. There is a
reliability guard — sentences under eight words are marked *uncertain* rather than judged —
and these slipped past it because they clear the word threshold while carrying no
syntactic content.

The honest fix is a better notion of what counts as a sentence, not a different model.

### 3 — machine sentences missed at p = 0.014

> "They are big and can have a positive impact on people's lives."

> "I never thought much about it - it was just our way of life."

Evidence: predictability −0.6σ, word length −1.6σ. The signals point the right way and not
far enough.

**Why:** short, plain, conversational. There is almost nothing to measure — no rhythm, no
vocabulary range, no room for constructional repetition. A model asked to write simply
produces text that is genuinely indistinguishable at this length.

This is a floor, not a bug. A single short sentence carries too little information to
attribute.

### What they share

Both failures are the same one: **the detector measures how text differs from typical
student essays.** When the text is not a sentence, or when there is too little of it, the
comparison is meaningless. That framing is the tool's real limitation, and it applies to
every detector of this kind — most do not say so.

## The failure that nearly shipped

Worth recording, because no metric on this page would have caught it.

The brief names the realistic case: *a paragraph a person wrote and a model later polished*.
Our corpus contains no such document — every essay is wholly human or wholly machine. The
model therefore learned to read the **document** rather than the sentence, and
`essay_length_cv`, a whole-essay statistic, carried the largest weight of any feature.

On a mixed essay, the human paragraphs lifted those statistics and dragged every sentence
toward "human". The same machine sentences went from **44.6% caught in their own document to
5.6% caught when embedded in a human one**.

All nine document-context features were removed. A sentence's score no longer depends on
what surrounds it — the failure is not reduced but structurally impossible. AUROC fell from
0.955 to 0.883, and essay-level detection of machine text rose from 80% to 93%. The higher
number had been measuring the wrong task.

It was found by pasting a realistic essay into the finished interface. **A test set drawn
from the same construction as the training set cannot tell you the training set was the
wrong shape.**

## What this evaluation does not cover

- English only; US school and college-application writing
- GPT-3 and GPT-4 era generations — newer models produce different, likely harder text
- Non-native writing is represented by TOEFL test-takers, one population
- Technical and academic prose is out of domain and produces markedly more false positives
- 921 essays, 9,700 sentences. Every figure carries the uncertainty of that scale, which is
  why intervals are quoted rather than point estimates
