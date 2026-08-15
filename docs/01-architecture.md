# Architecture and stack

Decisions with the reasoning attached, so each one can be defended or overturned on its
merits.

---

## Stack

| Layer | Choice | Why this and not the obvious alternative |
| --- | --- | --- |
| Scoring backend | **Python + FastAPI** | The transformers ecosystem is Python. Nothing else is close for extracting token-level probabilities. FastAPI over Flask for async and typed request/response models |
| Model runtime | **PyTorch + HuggingFace transformers** | Standard; runs on CPU at our model sizes |
| Scoring models | **GPT-2 (124M)** + **DistilGPT-2 (82M)** | See "model choice" below — this is the most consequential trade-off in the project |
| NLP utilities | **spaCy** (`en_core_web_sm`) | Sentence segmentation and POS tags for construction diversity. Rule-based splitting breaks on "Dr." and quoted dialogue |
| Stats / modelling | **NumPy, scikit-learn** | Logistic regression, calibration, metrics. Deliberately not deep learning — see PRD §6 |
| Frontend | **React + Vite + Tailwind** | Highlighting spans inside flowing text with hover evidence is a real UI problem; React handles it cleanly. Vite for fast iteration. Visual design is worked out in Claude Design first, then implemented here — the evidence UI is the hardest design problem in the project and worth resolving before writing components |
| Charts | **Recharts** | Calibration curve and per-signal bars |
| Storage | **None at runtime** | The app is stateless: text in, evidence out. No essays are persisted — appropriate for a tool handling student writing. Datasets live on disk as parquet/CSV for the offline pipeline |

### Why not Streamlit or a notebook

Fastest path, and explicitly ruled out: the brief asks for "a working application with a
real interface, not a script and not a notebook." A Streamlit page would also make the
evidence UI — inline highlighting with per-sentence hover detail — awkward to build well.

### Model choice: the real trade-off

Binoculars as published uses ~7B-parameter model pairs. We use GPT-2 and DistilGPT-2.

**Cost:** weaker raw separation. Small models are worse at predicting fluent modern prose,
so the perplexity gap between human and machine text narrows.

**Why we accept it:**
- CPU-only inference, a few seconds per essay, on any laptop a reviewer might use. A
  detector nobody can run is not a detector.
- The two models are genuinely related (DistilGPT-2 is distilled *from* GPT-2), which is
  exactly the relationship the Binoculars ratio needs.
- We are not resting on this one signal. It contributes to an ensemble of four families,
  which is the point of the design.

Model choice sits behind a config flag. Swapping in a larger pair is a one-line change, and
the evaluation harness will re-run against it — so the trade-off is measured, not assumed.

**We will measure it.** A larger pair will be run once on Colab GPU and the accuracy
difference reported as an ablation. "We ship small models for portability, and here is
exactly what that costs" is a defensible position; choosing small models without checking
is not.

One constraint this creates, worth stating because getting it wrong invalidates everything:
**the model that computes features at training time must be the model that computes them at
inference time.** Different models produce different feature distributions, so a classifier
fitted on 7B-model features and served with GPT-2 features is scoring noise. The ablation is
therefore a *complete parallel run* — features, fit, evaluation — not a swapped model at
serving time.

### Where Colab fits

GPU compute is used offline only; the shipped app stays CPU-only.

| Task | Where | Why |
| --- | --- | --- |
| Generating the machine + polished essay sets | Colab | The largest single time cost on Day 1 |
| Feature extraction over ~25k essays | Colab | Hours on CPU, minutes on GPU — same small models, just faster |
| Larger-model ablation | Colab | Needs the memory; runs once, reported as a finding |
| Serving `/analyse` | Local CPU | A detector a reviewer cannot run is not a detector |

Artifacts are written to Drive as they are produced rather than held in session state —
free Colab disconnects, and losing a six-hour generation run on Day 1 would be costly.

---

## Structure

```
essay-detector/
  backend/
    app/
      main.py               FastAPI app, CORS, /analyse
      schemas.py            typed request/response
      scoring/
        lm_probabilities.py token log-probs, ranks, entropy from the LM
        binoculars.py       perplexity / cross-perplexity ratio
      signals/
        token_signals.py    family A
        rhythm_signals.py   family B
        lexical_signals.py  family C
        reference.py        family D — z-scores against the human corpus
      model/
        classifier.py       logistic regression + calibration
        smoothing.py        context smoothing across neighbours
        explain.py          per-signal contributions → evidence
      pipeline.py           segment → score → signal → combine → explain
    data/
      build_dataset.py      assemble human / AI / polished sets
      generate_ai.py        generate the machine essays
      fit_reference.py      build the reference distribution
    eval/
      evaluate.py           metrics, per-group breakdown, calibration
      find_failures.py      surface the confident mistakes
      bias_report.py        ELL vs non-ELL false-positive rates
    artifacts/              fitted model + reference stats (committed)
    tests/
  frontend/
    src/
      components/
        EssayInput.tsx
        AnnotatedEssay.tsx  the highlighted text
        EvidencePanel.tsx   why this sentence was flagged
        DocumentSummary.tsx passages, never a bare percentage
        BiasNotice.tsx      measured FPR by group, in the product
      lib/api.ts
  docs/
  datasets/                 gitignored; build script regenerates
```

The split mirrors the pipeline: **scoring** (ask the LM for numbers) is separate from
**signals** (turn numbers into features) is separate from **model** (turn features into a
judgement). Each layer is testable alone, and the separation is what lets us say the LM
never makes the call.

---

## Request flow

```
POST /analyse  { text }

 1. segment              spaCy → sentences, with character offsets kept for the UI
 2. score                one LM pass over the full document; per-token log-prob,
                         rank, entropy. Full-document context matters — a sentence
                         scored in isolation loses the conditioning that makes
                         predictability meaningful
 3. signals              per sentence: families A–C from the tokens and text;
                         family D converts each to a z-score against the reference
 4. combine              logistic regression → raw probability per sentence
 5. smooth               blend with neighbours (AI sentences cluster — SenFlow)
 6. calibrate            → probability; threshold at ≤1% FPR
 7. explain              coefficient × value per signal, ranked, phrased in English

→ { sentences: [ { text, span, probability, band, evidence[] } ],
    document:  { flagged_passages, coverage, uncertainty },
    reference: { corpus, n, caveats } }
```

Two details worth defending:

**Scoring in document context, not sentence in isolation.** Predictability only means
something given what came before. A sentence scored cold looks more surprising than it is.

**Smoothing after scoring, not before.** Editing is clustered — people polish a paragraph,
not alternate sentences. Smoothing exploits that without letting one loud sentence drag its
neighbours across the threshold; the smoothing weight is a fitted parameter, not a guess.

---

## Offline pipeline

Runs once, produces committed artifacts, so the app starts instantly and reviewers can
reproduce every number.

```
build_dataset.py    PERSUADE 2.0 + Liang et al. → human set, ELL flag preserved
generate_ai.py      same prompts → machine essays, several models/temperatures
                    → polished essays: human text + "improve this"
fit_reference.py    reference distribution from human essays only
train.py            fit + calibrate the classifier on a train split
evaluate.py         held-out metrics, per group, calibration curve
find_failures.py    the three confident mistakes
bias_report.py      ELL vs non-ELL FPR
```

Reference statistics are fitted on **human essays only**. Fitting them on the mixed corpus
would leak the machine distribution into the notion of "normal" and quietly weaken every
z-score.

---

## What the interface has to get right

The brief's real test is whether a reader can **argue with a flag**. So:

- **Highlight in place.** Colour sits on the sentence in the essay, at three levels
  (likely human / uncertain / likely machine). Uncertain is a real state, not a fudge.
- **Evidence on demand.** Click a sentence: the signals that fired, each with its z-score
  and a plain-English reading — "sentence-length variation is 1.8σ below typical for
  student essays" beats "burstiness: 0.23".
- **Passage summary, never a bare percentage.** "Two passages flagged, 6 of 31 sentences"
  is actionable; "73% AI" is not.
- **The bias notice ships in the product.** Measured false-positive rates by group, on
  screen. A fairness caveat that only exists in a README is a fairness caveat nobody reads.

---

## Risks

| Risk | Mitigation |
| --- | --- |
| Small models separate poorly | Ensemble not single-signal; larger pair behind a config flag; report measured numbers either way |
| Polished text is genuinely hard | Expected — it is the known failure case. Report it as a distinct class rather than hiding it in an average |
| ESL false positives | Measure on real ELL-flagged data; report; show which signals cause it. Fix if possible, disclose regardless |
| CPU inference too slow | Cap analysed length; single batched pass; models load once at startup |
| Four days | MVP path is signals → logistic regression → UI. Binoculars ratio and calibration are additive, not blocking |
