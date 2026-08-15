# Finding 7 — the 7B pair is fairer, not more accurate

We ship GPT-2 (124M) + DistilGPT-2 (82M) for CPU portability. This is the measured cost of
that decision: a complete parallel run with **Falcon-7B + Falcon-7B-Instruct** — the pair the
Binoculars paper found best — in 4-bit on a Colab T4.

The run had to be end-to-end (features → fit → evaluate), because feature distributions are
model-specific: a classifier fitted on Falcon features and served GPT-2 features would be
scoring noise, not merely degraded.

## The 7B pair separates the classes far better

Raw feature means, human vs machine:

| | GPT-2 | Falcon-7B |
| --- | --- | --- |
| Human mean log-prob | −3.433 | −2.722 |
| Machine mean log-prob | −3.042 | −1.955 |
| **Separation** | **+0.391** | **+0.767** |

Nearly double. On its own terms the larger model is clearly the better instrument.

## But it does not produce a better detector

| Feature set | In-domain | Cross-domain | Worst pair |
| --- | --- | --- | --- |
| Style only (23) | 0.940 | 0.889 | 0.797 |
| GPT-2 tokens only | 0.834 | 0.630 | 0.297 |
| 7B tokens only | 0.843 | 0.594 | 0.254 |
| **Style + GPT-2 (shipped)** | **0.979** | **0.930** | **0.803** |
| Style + 7B | 0.965 | 0.907 | 0.775 |
| Style + both | 0.980 | 0.928 | 0.796 |

**The shipped combination is the best of the six.** Adding the 7B features on top of GPT-2's
changes nothing (0.979 → 0.980), and replacing them is slightly worse.

The explanation is in the third row: alone, the two token families score almost identically
(0.834 vs 0.843) despite the 7B pair separating raw perplexity twice as well. Both are the
weaker family here; style features carry most of the signal, and a sharper version of the
weaker signal has little left to add.

This was not the expected result. The prediction in the architecture doc was that small
models would cost accuracy and we would accept it for portability. What the measurement
actually shows is that **on this corpus the cost is zero** — which is a stronger position
than the one we planned to defend, and it is only knowable by having run it.

## The 7B pair *is* meaningfully fairer

The important result. On human text only:

| | Native | Non-native | Gap |
| --- | --- | --- | --- |
| GPT-2 log-prob | −3.472 | −3.041 | **+0.431** |
| 7B log-prob | −2.842 | −2.474 | **+0.368** |

The absolute gap barely moves. But bias only matters relative to the real signal, and the 7B
pair's signal is twice as large:

| | ESL bias | Human/machine signal | **Ratio** |
| --- | --- | --- | --- |
| GPT-2 | +0.431 | +0.391 | **1.10** |
| Falcon-7B | +0.368 | +0.767 | **0.48** |

**Under GPT-2 the ESL bias is larger than the signal it is supposed to measure.** Under the
7B pair it is less than half of it — better than twice as fair by this measure.

This supports the Binoculars paper's claim of reduced bias, and gives a mechanism: larger
models are better at predicting *fluent* text specifically, so the gap they open is between
machine and human writing rather than between predictable and unpredictable writing.

## Decision

**Ship GPT-2**, on the evidence rather than the assumption:

- It gives the best detector of the six configurations tested
- It runs on any laptop, CPU-only, in seconds
- The accuracy argument for 7B does not survive measurement

**And report the fairness gap honestly.** A production deployment where false accusations
carry real cost should use the larger pair, because bias-to-signal 0.48 versus 1.10 is a
serious difference for the group most likely to be wrongly flagged. That belongs in the
write-up as a limitation of the shipped configuration, not as a footnote.

The mitigation available to us: since the ESL bias enters through the token-probability
features, the fitted model's reliance on them is checkable and controllable — which is the
next thing to verify.

## Minor

The 7B run scored 9,698 sentences against GPT-2's 9,680, because Falcon's 2048-token context
covers essays that exceeded GPT-2's 1024. The comparison above uses the 9,680 sentences
common to both, so it is like-for-like.
