# Finding 11 — what we did about the three failures

Finding 10 documented three confident mistakes. This is an honest account of which are
handled, which are mitigated, and which cannot be fixed within this design.

## Failure 3 — short sentences missed. **Handled.**

Machine sentences like *"I never thought much about it - it was just our way of life."*
scored p = 0.003. Twelve words carry no measurable rhythm, vocabulary breadth or
constructional repetition.

The detector abstains: sentences under eight words (8.6% of the corpus) are marked
**uncertain** regardless of score, rather than being cleared or flagged.

**A gap this check exposed:** the abstention lives in `Detector.verdicts()`, but the
evaluation was computing `p >= threshold` directly — so the published numbers described a
system slightly different from the one that ships. Corrected; the effect is small but real:

| | As first reported | As shipped |
| --- | --- | --- |
| Human false positives | 1.1% | **0.9%** |
| Polished caught | 48.2% | 47.2% |

Fairness numbers are unchanged (0.00% / 1.08%). Reporting a metric for a decision rule the
product does not use is the kind of error that is easy to make and hard to notice.

## Failures 1 & 2 — technical writing flagged. **Not fixed. Documented.**

Two human CS224N sentences scored p = 1.000. They are lab reports, not essays: uniform
sentence length, heavy connectives (+4.5σ), consistent register — every property we treat as
machine-like is also a property of competent formal academic prose.

Quantified across the corpus, human false positives by domain:

| Domain | False-positive rate |
| --- | --- |
| College essays | **0.00%** (n=2,370) |
| Hewlett (8th grade) | **0.00%** (n=2,107) |
| TOEFL | 1.08% (n=555) |
| **CS224N (technical reports)** | **2.61%** (n=1,074) |

Zero false positives on the two sets of actual student essays; 2.61% on technical writing.
The tool is accurate on its intended domain and misfires outside it.

### An automatic out-of-domain warning: tried, does not work

The obvious mitigation is to detect that pasted text is unlike a student essay and warn
before scoring. We tested it — mean absolute z-score against the essay reference
distribution:

| Domain | Mean \|z\| | Flagged as out-of-domain at the 95th percentile |
| --- | --- | --- |
| College essays | 0.674 | 4.7% |
| TOEFL | 0.750 | 4.7% |
| Hewlett | 0.737 | 5.5% |
| **CS224N** | **0.801** | **6.7%** |

6.7% against a ~5% baseline is not separation. At sentence level, technical writing is not
far enough from essay writing on these features for a distance measure to catch it — which
is unsurprising, since the same overlap is what causes the false positives in the first
place.

Recorded as a tested and rejected approach rather than an untried idea. A document-level
classifier trained on genre might work, and is out of scope here.

### What ships instead

The scope limitation is stated plainly — in the README, and in the product interface next
to the results. The tool is built for college admissions essays. Feeding it technical
reports, creative writing or literature reviews will produce false positives, and we can
name the rate on the one out-of-domain corpus we have.

## The honest summary

One failure is handled by abstention. The other is a property of the design: **the detector
measures how text differs from typical student essays**, so text that is not a student essay
breaks the comparison. Fixing that means a genre classifier, which is a different project.

Stating the limitation and its measured size is more useful to a reader than a mitigation
that does not work.
