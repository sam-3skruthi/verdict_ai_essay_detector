# Verdict — PRD

An AI-detection instrument for college admissions essays. Shows **where** and **why**,
not a percentage.

Working name: **Verdict**. (Placeholder — rename freely.)

---

## 1. The problem, as the brief frames it

Three constraints drive every decision below:

1. **Not a wrapper.** "The model must not make the judgement call while your app relays
   the verdict." Using an LM as an *instrument* — extracting token probabilities and doing
   our own analysis on those numbers — is explicitly endorsed.
2. **Show where and why.** "'73% AI' gives a reader nothing they can act on and nothing
   they can argue with." Every flag needs visible evidence.
3. **The realistic case is a polished paragraph.** A person wrote it, a model smoothed it.
   So detection has to work at sentence and passage level, not whole-document.

Plus an explicit fairness ask: these detectors habitually flag people who learned English
as a second language. If ours does, they want to know we spotted it.

## 2. What the research says

| Finding | Source | What it means for us |
| --- | --- | --- |
| Contrasting two related LMs (perplexity ÷ cross-perplexity) beats trained detectors, zero-shot | Binoculars, ICML 2024 (arXiv 2401.12070) | Strongest single signal available without training data |
| Conditional probability curvature works with one model | Fast-DetectGPT, ICLR 2024 (arXiv 2310.05130) | Cheaper alternative; better precision on some domains |
| >50% of TOEFL essays by non-native writers misclassified as AI; near-perfect accuracy on native 8th-grade essays | Liang et al., *Patterns* 2023 (arXiv 2304.02819) | The bias is real, large, and measurable. Cause: limited vocabulary range → **low perplexity** → looks machine-like |
| Binoculars is *less* biased against non-native writers than commercial detectors | Binoculars paper | A perplexity **ratio** cancels some of what raw perplexity punishes |
| Detectors fail hardest on LLM-*improved* human text; false positives dominate | arXiv 2508.08096 | Exactly the brief's "realistic case" — this is where we must not overclaim |
| AI sentences cluster; an ambiguous sentence is readable from its neighbours | SenFlow (arXiv 2606.18946) | Justifies context smoothing over independent per-sentence scoring |

The bias mechanism matters most. Non-native writing is *predictable* — narrower vocabulary,
more regular grammar — and predictable is exactly what a perplexity detector calls machine.
Any detector leaning on raw perplexity inherits that bias by construction. Naming that
mechanism, measuring it, and showing which signals cause it is a large part of what makes
this project honest rather than another 97% claim.

## 3. What we are building

A web app. Paste an essay, get back:

- **Per-sentence verdicts** with a confidence band, not a single document number
- **Evidence per flagged sentence**: which signals fired, how far each sits from the human
  reference distribution, in plain language
- **A document summary** that reports flagged *passages*, never a bare percentage
- **An honest uncertainty band** — sentences the detector cannot call are shown as
  uncertain rather than forced into a class
- **A bias panel** stating measured false-positive rates by writer group, visible in the
  product, not buried in a report

### Explicit non-goals

- No accusation. The output is evidence for a human reader, phrased as such.
- No model-writes-the-verdict path anywhere in the system.
- No leaderboard-chasing accuracy claims.

## 4. How it works — the short version

```
essay
  ↓ segment into sentences (keep document context)
  ↓ score each sentence through a small local LM → token-level probabilities
  ↓ compute four families of signals
  ↓ z-score each against a human-essay reference distribution
  ↓ combine with our own logistic regression (interpretable coefficients)
  ↓ smooth across neighbouring sentences
  ↓ calibrate to a probability, threshold at a low false-positive rate
evidence + verdict
```

The LM produces **numbers**. Every judgement after that is ours, in code we wrote, with
coefficients we can print.

## 5. The signals

Four families. The mix is the point — a detector resting on perplexity alone is the biased
one.

**A. Token-probability signals** (from a small local LM)
- Mean token log-probability (perplexity)
- **Binoculars-style ratio**: perplexity ÷ cross-perplexity between two related models
- Token rank statistics — where the actual token sat in the model's ranked predictions
- Top-k hit rate — fraction of tokens that were the model's first or top-10 guess
- Predictive entropy
- **Log-probability burstiness** — variance across the sentence. Human writing lurches
  between the obvious and the surprising; generated text is level.

**B. Rhythm** (no model needed)
- Sentence-length coefficient of variation — the brief's "sentence rhythms are more even"
- Clause and punctuation-density variance
- Paragraph regularity

**C. Lexical and constructional**
- Type-token ratio, MTLD
- Syntactic construction diversity — the brief's "repeats a narrower set of constructions"
- Discourse-marker density (*Moreover*, *Furthermore*, *In conclusion*)
- Function-word distribution

**D. Corpus-relative**
The brief notes some differences "only appear when a passage is compared against a body of
other writing." Every signal above is converted to a **z-score against a reference
distribution built from human essays**, so a flag means "unusual relative to how students
actually write", not "unusual in the abstract".

## 6. Combination and calibration

**Logistic regression**, deliberately, over anything stronger. Two reasons:

1. Each coefficient × feature value is a **contribution** — that *is* the "why" the brief
   demands. A gradient-boosted model would score better and explain worse.
2. It exposes which signals drive the ESL bias, which a black box would hide.

Probabilities are **calibrated** (Platt/isotonic on a held-out split), and the operating
threshold is set at a **low false-positive rate (target ≤1%)** rather than at maximum
accuracy. The asymmetry is deliberate and defensible: wrongly clearing an AI essay costs
far less than wrongly accusing a student.

## 7. Data

| Set | Source | Role |
| --- | --- | --- |
| Human essays | **PERSUADE 2.0** — 25,996 argumentative essays, US grades 6–12, collected before ChatGPT | Reference distribution + human class |
| ESL subset | PERSUADE's **English Language Learner flag** | Bias measurement on real data, not proxies |
| Native/non-native pair | **Liang et al. release** — TOEFL essays + US 8th-grade essays | Independent replication of the published bias finding |
| Machine essays | Generated by us from the same prompts, several models, several temperatures | AI class |
| **Polished essays** | Human essays passed through a model with "improve this" | The realistic case, and our hardest test |

The polished set matters most. Fully-generated text is the easy case; human-written-then-
smoothed is what actually lands in an admissions office, and what the literature says
detectors get wrong.

We document what the data does **not** cover: argumentative school essays, US students,
English only. A detector built on this will behave unpredictably on personal-statement
prose, other languages, or other education systems — and we say so rather than implying
general coverage.

## 8. Evaluation — the section that earns the credit

Reported on our own held-out test set:

- Accuracy, precision, recall, **AUROC**, and **TPR at 1% FPR** (the metric that matters
  when false accusations are the harm)
- **Broken out by group**: human / AI / polished, and ELL / non-ELL
- **A calibration curve** — do our stated confidences mean anything?
- **Three essays it gets confidently wrong**, with our theory of why. Required by the brief
  and, honestly, the most informative part of any detector report.
- **The bias number, stated plainly.** If ESL false positives are higher, that goes in the
  README and in the app, not in a footnote.

## 9. Scope, given four days

**Must ship**
Sentence-level detection · evidence display · dataset built and documented · honest
evaluation including the three failures and the bias measurement · real web interface

**Should ship**
Binoculars-style two-model ratio · calibration curve · uncertainty band

**Won't ship** (and will say so)
Multilingual support · adversarial/"humanizer" robustness · fine-tuned transformer
classifier · authorship attribution to a specific model

## 10. What "done well" looks like

A reader disagreeing with a flag can see exactly which signal caused it and how far from
typical it was — and can argue back. That is the difference between an instrument and an
oracle, and it is what the brief is asking for.
