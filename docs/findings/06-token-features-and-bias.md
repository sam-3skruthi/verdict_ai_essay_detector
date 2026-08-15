# Finding 6 — token probabilities help, and carry the ESL bias

Token features are in (9,680 of 9,700 sentences, 99.8%). All three predictions from the
literature hold, and one large problem surfaced with them.

## The sanity check passed

| | Human | Polished | Machine |
| --- | --- | --- | --- |
| Mean log-prob | −3.433 | −3.077 | **−3.042** |
| Log-prob SD | 2.693 | 2.463 | 2.634 |
| Top-1 rate | 0.367 | 0.390 | **0.432** |
| Median rank | 6.53 | 3.88 | **3.70** |
| Binoculars ratio | 0.905 | 0.847 | **0.808** |

Machine text is less surprising, more often the model's first guess, and separates on the
Binoculars ratio. Polished text again sits between the two.

## They earn their place — in combination, not alone

| Feature set | In-domain | Mean cross-domain |
| --- | --- | --- |
| Style only (23) | 0.940 | **0.889** |
| **Token only (17)** | 0.834 | **0.630** |
| **Combined (40)** | **0.979** | **0.930** |

Two things worth stating plainly:

**Token features are the weaker family here.** 0.834 alone against style's 0.940. The
literature would predict the reverse — but the literature uses 7B model pairs, and we are
running GPT-2 (124M) on a CPU budget. This is the measured cost of that trade-off, and it is
the ablation the architecture doc promised.

**They still add real value.** 0.940 → 0.979 in-domain, 0.889 → 0.930 cross-domain. The two
families make different mistakes, which is exactly what an ensemble needs. Had they added
nothing, the honest move would have been to drop them and say so.

## ⚠️ The ESL bias, reproduced in our own data

Token-only transfer collapses in a specific pattern — every failure involves TOEFL:

| Train → Test | AUROC |
| --- | --- |
| toefl → cs224n | **0.297** |
| toefl → hewlett | 0.368 |
| toefl → college_essay | 0.353 |
| hewlett → toefl | 0.379 |
| cs224n → toefl | 0.425 |
| *(all pairs not involving toefl)* | 0.834 – 0.913 |

Below 0.5 is worse than chance — the model is systematically inverted.

The cause is visible in the raw feature means, on **human text only**:

| | Mean log-prob | Median rank | Binoculars |
| --- | --- | --- | --- |
| Native writers | −3.472 | 8.35 | 0.915 |
| **Non-native writers** | **−3.041** | **3.91** | **0.839** |

Non-native human writing is **+0.431 log-prob more predictable** than native human writing.
For scale, the entire human→machine gap is **+0.391**.

**The native/non-native gap is larger than the human/machine gap.** A detector resting on
perplexity is not primarily detecting machines; it is detecting predictable writing, and
non-native writers write predictably — narrower vocabulary, more regular grammar. This
reproduces Liang et al. (*Patterns*, 2023) on our own corpus, from first principles.

It also explains the inversion: trained on TOEFL, the model learns "predictable = human"
(because TOEFL humans are predictable), then applies that rule elsewhere and gets everything
backwards.

## The style features do not carry the same bias

Same comparison, style features:

| | `essay_length_cv` | `local_smoothness` | `essay_informal_rate` |
| --- | --- | --- | --- |
| Native | 0.500 | 0.543 | 0.0186 |
| Non-native | 0.404 | 0.515 | **0.0219** |

The gaps are far smaller, and `essay_informal_rate` runs in the *opposite* direction —
non-native writers use slightly more informal markers, which pushes them toward "human"
rather than away from it.

This is the strongest practical argument for the four-family design. A perplexity-only
detector inherits this bias by construction. Mixing in signals that measure rhythm and
register dilutes it.

## What this changes

1. **Bias measurement is not a footnote.** It is a headline result with a mechanism we can
   explain and evidence for.
2. **Feature weights must be inspected for it.** If the fitted model leans on
   `gpt2_mean_logprob`, it will punish ESL writers. That is checkable, and will be checked.
3. **The threshold decision is vindicated.** Operating at a low false-positive rate matters
   most for the group most likely to be falsely flagged.
4. **The Binoculars ratio partly helps** (0.915 vs 0.839 native/non-native, a smaller gap
   proportionally than raw log-prob) — consistent with its paper's claim of reduced bias,
   though it does not eliminate it.

## Minor: 20 unscored sentences

0.2% of the corpus, all human, all trailing sentences of the longest essays (890–980 words)
that exceed GPT-2's 1024-token context. Documented rather than hidden: it is a small
systematic loss affecting only long human essays, and the production pipeline will need a
windowing strategy for documents beyond the context limit.
