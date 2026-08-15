# Finding 2 — the bias analysis needs the whole corpus, not the test split

Checked before building anything, because the answer changes how the experiment has to be
run — and finding it at reporting time would mean redoing the work.

## The problem

The bias measurement the brief asks for compares false-positive rates for native and
non-native writers. Run on the held-out test split alone, that is **13 native and 17
non-native essays**. Wilson 95% intervals at that size:

| Observed | Interval |
| --- | --- |
| 0 of 13 native flagged (0%) | [0.0%, 22.8%] |
| 1 of 13 native flagged (7.7%) | [1.4%, 33.3%] |
| 3 of 17 non-native flagged (17.6%) | [6.2%, 41.0%] |

The intervals span tens of points and overlap almost entirely. Any bias claim from them
would be noise dressed as a finding — precisely the "97% claim we don't believe" failure the
brief warns about, in the other direction.

## What actually gives usable precision

| Level | Native | Non-native | CI width at 10% |
| --- | --- | --- | --- |
| Test essays | 13 | 17 | ~40 pts |
| **All essays** | 88 | 91 | ~12 pts |
| **All sentences** | 2,108 | 555 | 2.6 / 5.0 pts |

## Decision

The bias analysis runs on **all 179 human essays (2,663 sentences)**, not the test split,
and is reported **with confidence intervals**.

This is defensible, and the reason matters: the bias measurement is not a performance claim.
It asks "does this detector treat two groups differently", which is a property of the fitted
model applied to data — the same question whether or not those essays were used in fitting.
Reporting it on the full corpus buys precision without inflating any accuracy number.

**What we will not do:** quote accuracy on the full corpus. Accuracy stays on the held-out
test split, where train contamination would inflate it. The two numbers come from different
populations and the report will say so explicitly rather than blurring them together.

Sentence-level intervals are tighter but the sentences within one essay are not independent
— one writer's habits repeat across their own sentences. The report leads with the
**essay-level** number and its ~12-point interval, and gives the sentence-level figure as
supporting detail rather than treating 2,663 as 2,663 independent observations.

## Note on group sizes

Non-native writers contribute 91 essays but only 555 sentences, against 2,108 for native
writers — TOEFL responses are much shorter (107 words vs 377). Any sentence-level comparison
must be a **rate per group**, never a pooled count, or the larger group dominates.
