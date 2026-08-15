# Finding 13 — the feature-contract check caught a real bug

`verify_features.py` was written on the assumption it would pass and act as documentation.
On its first real run it failed, and it was right to.

## What it reported

```
  TOEFL_real_91_0084 (107 words)      ok
  CS224N_gpt3_145_0057 (131 words)    ok
  CS224N_real_145_0014 (171 words)    FAIL gpt2_mean_logprob  max diff 0.258
                                      FAIL gpt2_logprob_sd    max diff 0.409
                                      FAIL gpt2_median_rank   max diff 3.000
  CS224N_real_145_0031 (234 words)    FAIL gpt2_median_rank   max diff 0.500
  CS224N_gpt3_145_0041 (113 words)    ok
```

## The cause

The three that passed contain no newlines and no repeated spaces. The two that failed
contain both.

| Essay | Newlines | Double spaces | Result |
| --- | --- | --- | --- |
| TOEFL_real_91_0084 | 0 | 0 | ok |
| CS224N_gpt3_145_0057 | 0 | 0 | ok |
| **CS224N_real_145_0014** | **1** | **3** | fail |
| **CS224N_real_145_0031** | **2** | 0 | fail |
| CS224N_gpt3_145_0041 | 0 | 0 | ok |

Training extracted features from `" ".join(sentences)`, which collapses newlines and
repeated spaces before GPT-2 sees the text. The request-time pipeline scored the pasted text
as-is. GPT-2 tokenises `"\n\n"` differently from `" "`, so every token boundary after the
first paragraph break shifted, and the per-sentence aggregations no longer described the
same spans.

**18% of essays in the corpus contain whitespace that differs from the joined form.** On
those, the served features would not have been the features the model was fitted on, and
every prediction would have been quietly wrong. Nothing would have raised; the output would
have looked entirely normal.

## The fix

The pipeline now scores a whitespace-normalised copy — `" ".join(sentence_texts)` — which is
identical by construction to what training scored.

Two sets of offsets now exist, deliberately:

- **scoring offsets** index into the normalised text and are what the language model sees
- **display offsets** index into what the user pasted and are what the interface highlights

Separating them is the point. The model must see exactly what it was trained on; the reader
must see marks land on their own text.

The verifier's token tolerance was tightened from 0.15 to **0.01** at the same time. The
loose figure had been set to accommodate this very divergence — which, in hindsight, was
tolerating the bug rather than testing for it. With both paths building the string the same
way, only floating-point variation remains.

## Also fixed: a scikit-learn version mismatch

The same run printed `InconsistentVersionWarning: Trying to unpickle estimator
StandardScaler from version 1.8.0 when using version 1.9.0`. Unpickling estimators across a
minor version can change behaviour silently. `scikit-learn` is now pinned to `==1.8.0`, the
version that produced the committed artifacts.

## Why this matters more than the bug itself

Three of five essays passed. Had the check sampled only clean essays, or had the tolerance
stayed at 0.15, this would have shipped — and the failure mode is one no amount of looking
at output would reveal, because wrong predictions from a detector look exactly like right
ones.

The general lesson: when a model is fitted by one code path and served by another, the
contract between them needs a test that *compares actual values*, and its tolerance has to be
tight enough to fail.
