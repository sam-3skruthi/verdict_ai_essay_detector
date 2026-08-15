# Finding 8 — the fitted model falsely flags 8.6% of non-native writers

Full verification pass over everything built so far. The pipeline is reproducible and every
published number reproduces exactly — and the same pass surfaced the most serious problem in
the project.

## Reproducibility

Re-ran all three build scripts from raw source: `essays.parquet`, `sentences.parquet` and
`features_modelfree.parquet` are **byte-identical** to the committed versions.

Every headline number re-derived from scratch:

| Claim | Documented | Reproduced |
| --- | --- | --- |
| Essay-length confound | 0.860 | 0.860 |
| Sentence length (safe) | 0.532 | 0.532 |
| tf-idf baseline | 0.904 | 0.904 |
| Style-only (23 features) | 0.940 | 0.940 |
| Style cross-domain | 0.889 | 0.889 |
| Combined in-domain | 0.979 | 0.979 |
| Combined cross-domain | 0.930 | 0.930 |
| `essay_ttr` ρ with length | −0.81 | −0.808 |
| ESL log-prob gap | +0.431 | +0.431 |
| Bias/signal, GPT-2 → 7B | 1.10 → 0.48 | 1.10 → 0.48 |

## Confidence intervals — the headline is softer than it looks

Bootstrapped by **essay**, not sentence, since sentences within one essay are not
independent:

- **AUROC 0.979, 95% CI [0.963, 0.992]**
- Improvement from adding token features: **+0.038, 95% CI [+0.002, +0.090]**

The improvement is real — the interval excludes zero — but the lower bound of +0.002 means
it is *marginal*, not the decisive gain the point estimate suggests. Reported that way.

## Health checks, all clean

- **Overfitting**: train 0.988 vs test 0.979, gap +0.009 — no leakage
- **Single-feature dependence**: removing the most important feature (`binoculars_ratio`)
  costs only 0.017 AUROC. No single point of failure
- **Weight distribution**: style 59.9%, token 40.1% — the ensemble is genuinely mixed
- **`gpt2_mean_logprob`** — the most ESL-biased feature — ranks **21st of 40** by weight
  (+0.304). The model did not lean on it

The top weights are `essay_length_cv` (−2.20), `binoculars_ratio` (−2.19),
`bigram_repeat_rate` (−1.63), `essay_informal_rate` (−1.14). Rhythm, the normalised ratio,
and register — not raw perplexity.

## 🔴 And yet: 8.6% of non-native human sentences are flagged

Everything above suggested the design had contained the bias. Measuring the fitted model's
actual behaviour says otherwise. At a threshold set for 1% false positives overall:

| Group | False-positive rate | n |
| --- | --- | --- |
| Native writers | **0.0%** | 2,107 |
| **Non-native writers** | **8.6%** (±2.3%) | 555 |

**Every false positive in the corpus falls on non-native writers.** The overall 1% rate is
not one percent spread evenly; it is zero for one group and 8.6% for the other.

This is the harm the whole project is about, measured in our own system. It is worth being
precise about what went wrong, because the intermediate signals were all encouraging:

- Down-weighting raw perplexity **was not sufficient**. `gpt2_mean_logprob` ranks 21st, and
  the bias still came through — carried by correlated features rather than that one.
- Style features are **less** biased than perplexity, not unbiased. `essay_length_cv` was the
  top weight, and non-native writing genuinely has lower length variation (0.404 vs 0.500).
  The feature is measuring something real that happens to correlate with writer group.
- A **low overall FPR can hide a high per-group FPR**. Aggregate metrics are exactly the
  wrong tool for finding this.

## What follows

1. **This is a headline result, not a caveat.** It goes in the README and on screen in the
   product, as the brief asks: "if yours does, we'd like to know you spotted it."
2. **Group-wise thresholds are not the fix.** Applying a different bar by writer group means
   inferring who is a non-native speaker from their prose — worse than the original problem.
3. **What might help, to be tested:** dropping the features that correlate most with writer
   group and measuring the accuracy cost; abstaining more readily on sentences whose evidence
   rests mainly on predictability; and raising the threshold until per-group FPR is
   acceptable rather than aggregate FPR.
4. **The 7B ablation now reads differently.** Its bias/signal ratio of 0.48 against GPT-2's
   1.10 is not an abstract fairness metric — it is directly relevant to this 8.6%, and
   strengthens the case that a production deployment should use the larger pair.

The honest framing for the report: we built a detector that performs well in aggregate and
fails unevenly, we found it by looking, and we can say exactly which population it fails.
