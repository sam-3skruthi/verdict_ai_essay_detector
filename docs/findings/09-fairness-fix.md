# Finding 9 — the fairness fix, and what it costs

Finding 8 measured an 8.65% false-positive rate on non-native writers against 0.00% on
native writers. This is the fix, and an honest account of what was traded for it.

## Which features carried the bias

Each feature was tested on how well it predicts *writer group* among human essays only. If a
feature can tell a native writer from a non-native one, it is smuggling group membership
into a machine-detection verdict.

| Feature | Predicts writer group | What it measures |
| --- | --- | --- |
| `essay_hapax_rate` | **0.916** | Words used exactly once — i.e. vocabulary breadth, which is precisely what differs between the groups |
| `binoculars_ratio` | **0.857** | Predictability, which non-native writing has by nature. Also our 2nd-strongest detection feature |
| `bigram_repeat_rate` | **0.852** | Repeated constructions — non-native writers reuse constructions for reasons unrelated to being machines |
| `opening_diversity` | 0.812 | |
| `essay_length_cv` | 0.736 | Top detection weight, and still group-correlated |

None of these are broken. Each measures something real that happens to correlate with being
a second-language writer — which is exactly why the bias was hard to see: down-weighting raw
perplexity (finding 8) did nothing, because the bias was travelling through correlated
features instead.

## What was rejected

**Per-group thresholds.** Applying a different bar to non-native writers requires *inferring
who they are from their prose* — building the demographic classifier the whole problem is
about. Worse than the disease.

## What was shipped

Drop the top three group-predictive features, and set the threshold at the 99.5th percentile
of human scores **on the validation split** — not on the data we then report against, which
would flatter the number.

| | Baseline | **Shipped** |
| --- | --- | --- |
| Features | 40 | 37 |
| Test AUROC | 0.979 | 0.955 |
| **Non-native FPR** | **8.65%** | **0.72%** (95% CI [0.02%, 1.42%]) |
| Native FPR | 0.00% | 0.00% |
| Sentence recall (machine) | 75.0% | 34.1% |
| Sentence recall (polished) | 67.6% | 44.6% |

**A 12× reduction in false accusations, for less than half the sentence recall.**

## The recall number is misleading on its own

Sentence recall of 34% sounds close to useless. But the product does not judge isolated
sentences — it highlights passages inside an essay a reader is already looking at. At essay
level:

| Essay flagged if it contains… | Machine | Polished | Human (false) |
| --- | --- | --- | --- |
| ≥ 1 flagged sentence | **69%** | **70%** | 6.7% |
| ≥ 2 flagged sentences | 54% | 50% | 5.0% |
| ≥ 3 flagged sentences | 31% | 47% | 1.7% |

One flagged sentence is enough for a reader to look more closely, and roughly **70% of
machine and polished essays contain at least one**. The tool is far more useful than the
sentence-level figure implies — which is a good argument for reporting both rather than
whichever flatters more.

Worth noting the polished class is caught at essentially the same rate as fully-generated
text (70% vs 69%), and *better* at the stricter thresholds. Polished essays are longer, so
they offer more chances to catch the machine-smoothed passages.

## Why this trade was the right one

The tool produces **evidence for a human reader**, not verdicts. Under that framing the two
errors are not symmetric:

- A missed detection costs an admissions officer a prompt to look closer. They still see the
  clearest cases.
- A false positive puts a student under suspicion for writing in their second language. That
  is the harm that ends applications and produces lawsuits — and, per finding 8, it was
  landing on exactly one group.

We chose to be wrong in the direction that costs less. The other configurations remain
documented so the choice is visible and arguable, which is the point.

## Remaining honesty

0.72% is not zero, and the confidence interval reaches 1.42%. On 555 sentences we cannot
resolve it more finely than that. The residual bias is stated in the README and shown in the
product, not buried — and the 7B ablation (finding 7) is directly relevant: its bias/signal
ratio of 0.48 against GPT-2's 1.10 suggests a production deployment with real stakes should
use the larger pair.
