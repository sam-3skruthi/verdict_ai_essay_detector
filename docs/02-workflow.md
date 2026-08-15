# Build plan

Today is **11 August**. Submissions close **15 August, 23:59 IST** — four days.

Ordered so that a working, defensible submission exists by end of Day 3, and Day 4 is
improvement rather than rescue.

---

## Day 1 — data and signals

Everything downstream depends on the dataset, and it is the part that can't be rushed at
the end.

- [ ] Fetch PERSUADE 2.0; confirm the **ELL flag** survives into our tables
- [ ] Fetch the Liang et al. TOEFL / 8th-grade release
- [ ] Generate the machine set — same prompts, more than one model, more than one temperature *(Colab; write to Drive incrementally)*
- [ ] Generate the **polished** set — human essays with "improve this" applied *(Colab)*
- [ ] Freeze train / validation / test splits **by essay**, never by sentence, so no essay
      appears in two splits
- [ ] Implement token scoring: log-probs, ranks, entropy from GPT-2 *(feature extraction over the full corpus on Colab; identical models locally)*
- [ ] Implement signal families A–C
- [ ] Fit the reference distribution on **human essays only**

**Done when** a CSV of per-sentence feature vectors exists for every split, and a quick
histogram shows human and machine distributions actually differ on several signals. If they
don't, the signal set is wrong and it is far better to learn that on Day 1.

## Day 2 — the model and honest numbers

- [ ] Fit logistic regression on the training split
- [ ] Calibrate; pick the threshold at **≤1% FPR**
- [ ] Context smoothing across neighbouring sentences
- [ ] Per-signal contribution extraction — the "why"
- [ ] Full evaluation: AUROC, TPR@1%FPR, per group (human / AI / polished, ELL / non-ELL)
- [ ] Calibration curve
- [ ] **Pull the three confident failures** and write the theory for each
- [ ] Add the Binoculars ratio if Day 1 finished cleanly

**Done when** every number the report will quote exists, including the uncomfortable ones.
Get the bad news early — it shapes what the interface should claim.

## Day 3 — the application

- [ ] **Design the evidence UI in Claude Design first** — highlighting, hover panel, confidence bands, bias notice. Resolve the hard visual problem before writing components
- [ ] FastAPI `/analyse` wired to the pipeline
- [ ] React app: paste box → annotated essay
- [ ] Three-level highlighting, **uncertain as a real state**
- [ ] Evidence panel: signals, z-scores, plain-English readings
- [ ] Document summary in passages, never a bare percentage
- [ ] Bias notice **in the product**
- [ ] End-to-end test on a real essay

**Done when** the app runs from a clean clone and analyses a pasted essay. This is the
submission floor — everything after is upside.

## Day 4 — documentation and margin

- [ ] README: what it does, how to run it, what it can't do
- [ ] Evaluation report: metrics, the three failures, the bias finding
- [ ] Dataset documentation: sources, sizes, **what it does not cover**
- [ ] AI-usage disclosure
- [ ] Tests on the signal functions
- [ ] **Larger-model ablation on Colab** — full parallel run, reported as a finding (drop if time is short; it is upside, not floor)
- [ ] Push, submit, optional video

Day 4 is deliberately light. Something on Days 1–3 will take longer than planned; this is
where that slack lives.

---

## Cut order, if time runs short

Drop from the bottom:

1. Binoculars two-model ratio → single-model signals still work
2. Calibration curve → still report raw metrics
3. Context smoothing → per-sentence scores stand alone
4. Polished-essay class → report on human vs AI only, and **say so**

Never cut: sentence-level evidence, the three documented failures, the bias measurement.
Those are what the brief actually asks for, and cutting them to buy accuracy would be
optimising for the wrong thing.

## Guardrails

**Signals before models.** If the signals don't separate, no classifier saves it. Look at
the distributions on Day 1.

**Split by essay, not sentence.** Sentences from the same essay in both train and test
would inflate every number and invalidate the report.

**Reference stats from human text only.** Otherwise "normal" quietly absorbs the machine
distribution.

**Write down failures as they appear.** The three-mistakes section is a graded deliverable;
collecting them as they happen beats reconstructing them at midnight on the 15th.
