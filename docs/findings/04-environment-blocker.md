# Finding 4 — model weights cannot be downloaded in this environment

## What happened

`huggingface.co` returns **403 Forbidden** here; the sandbox allowlist covers PyPI, GitHub,
npm and a few others, and the Hub is not on it. GitHub is reachable, so code and data are
fine — only model weights are blocked.

```
403  https://huggingface.co/gpt2/resolve/main/config.json
200  https://raw.githubusercontent.com/huggingface/transformers/main/README.md
```

Also worth recording, since it constrains the environment: the PyPI `torch` wheel expects
CUDA libraries even on a CPU-only machine. `torch==2.4.1` installs and runs on CPU;
`transformers` had to be pinned to `4.44.2`, because 5.x requires torch ≥2.5 and silently
disables the PyTorch backend otherwise — it prints a warning and carries on, which would
have produced confusing failures much later.

## What this does and does not block

**Blocked:** running GPT-2 over the corpus to produce token statistics. That is the input to
signal families A and the Binoculars ratio.

**Not blocked:** everything else. The scoring code is written; rhythm and lexical signals
need no model; the corpus, splits and baselines are done.

## How the maths was verified without a model

Rather than assume the scoring code is correct until weights arrive, the arithmetic was
checked against hand-computed values using a randomly-initialised tiny model (vocab 7, five
positions) — enough to exercise every line:

| Check | Result |
| --- | --- |
| Token log-probs match a manual softmax lookup | pass |
| Rank is 1 exactly when the token was the argmax | pass |
| Ranks lie within [1, vocab] | pass |
| Entropy bounded above by log(V) | pass |
| A near-deterministic distribution gives entropy ≈ 0 | pass |
| A uniform distribution gives entropy = log(V) | pass |
| Sentence slicing selects the right tokens | pass |
| Tokens partition across sentences with no overlap or gap | pass |
| A sentence with no tokens returns empty rather than crashing | pass |

The last three matter most. An off-by-one in the offset matching would misattribute tokens
to neighbouring sentences and quietly corrupt every downstream feature, while still
producing plausible-looking numbers.

## Plan

Token scoring moves to **Colab**, which was already the plan for feature extraction — the
corpus is only 921 essays, so this is minutes of GPU time. The pipeline is unchanged:
scoring runs offline and writes a features table; the app consumes that table.

Ordering changes slightly: **rhythm and lexical signals (families B and C) are built first**,
here, since they need no model. That keeps progress moving and has an incidental benefit —
it produces a model-free baseline, which makes the token-probability family's contribution
measurable rather than assumed.
