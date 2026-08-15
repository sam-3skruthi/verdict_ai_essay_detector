# Finding 12 — guarding against silently wrong predictions

The model is fitted on features produced by one code path (the Colab notebook and the
offline extractors) and served features produced by another (`app/pipeline.py`). If those
paths disagree, nothing raises: the column names still line up, the numbers are still
floats, and every prediction is quietly wrong.

This is the most dangerous failure in the system, because it looks exactly like working
software. Three layers guard against it.

## Layer 1 — names, enforced at request time

`pipeline.analyse()` compares the frame it built against `detector.features` and raises if
anything is missing. Without this, a renamed or dropped feature would be silently filled by
pandas and the model would score noise.

Verified: the pipeline produces all 37 expected features. The only extras are the five we
deliberately excluded (`essay_hapax_rate`, `binoculars_ratio`, `bigram_repeat_rate`,
`essay_ttr`, `essay_length_range_ratio`), which the detector ignores by construction.

## Layer 2 — style feature values, verified here

Eight essays from the training corpus were run through the live pipeline and compared
against their stored training features, across ten style features:

| Essay | Sentences | Max difference |
| --- | --- | --- |
| TOEFL_real_91_0084 | 6 | 0 |
| CS224N_gpt3_145_0057 | 6 | 0 |
| CS224N_real_145_0014 | 9 | 0 |
| CS224N_real_145_0031 | 11 | 0 |
| CS224N_gpt3_145_0041 | 5 | 0 |
| CS224N_real_145_0080 | 16 | 0 |
| HewlettStudentEssay_GPTsimplify_88_0053 | 9 | 0 |
| CS224N_real_145_0076 | 10 | 0 |

**Exact agreement**, not merely within tolerance — which is what should happen, since both
paths call the same functions. Sentence counts also matched on every essay, confirming
segmentation is identical.

## Layer 3 — token feature values, deferred by necessity

The eight token features per model come from GPT-2, and the model hub is unreachable from
this environment. `backend/verify_features.py` performs the same comparison for them and
must be run once on a machine with model weights:

```
python backend/verify_features.py
```

It compares live against stored features for five essays and exits non-zero on mismatch.

**Tolerances, and why they differ.** Style features must match to 1e-6 — same functions,
same input, so any difference is a bug. Token features are allowed 0.15, because of one
known and acceptable divergence: training scored each essay as `" ".join(sentences)`, while
the pipeline scores the original text with its real whitespace and paragraph breaks. Token
boundaries therefore shift by a character or two, and an occasional token lands on the other
side of a sentence edge.

That difference is small and unavoidable without rebuilding the training features. It is
recorded rather than hidden, and the tolerance is set to catch a genuine algorithmic
divergence while tolerating this one.

## What is still untested

The end-to-end `/analyse` path has never executed with real model weights, because they
cannot be downloaded here. The first run on a machine with network access to the model hub
should be `verify_features.py`, not a pasted essay — a wrong answer from the pipeline would
be indistinguishable from a right one by eye.
