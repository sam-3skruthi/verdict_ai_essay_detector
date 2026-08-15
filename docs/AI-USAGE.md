# AI tool usage

The brief asks what tools were used and says the answer is not scored. Here it is honestly.

## What I used

Claude, throughout — reading the literature, planning, writing the code, running the
experiments, and building the interface. Google Colab for GPU work: token scoring over 9,700
sentences, and the Falcon-7B ablation.

## How the work was actually shaped

The order mattered more than the tooling. Signals and baselines came before any model, and
each stage was checked against something that could fail.

The first thing built was not a detector but a set of things that would invalidate one. A
tf-idf bag-of-words baseline scored **0.904** — better than several published detectors,
which is a warning rather than a result. Inspecting its weights showed it had learned CS224N
assignment vocabulary (`report`, `abstract`, `baseline`), and cross-domain testing confirmed
it: **0.904 in-domain, 0.51 across domains.** That set the honest bar at ~0.70 and shaped
every feature decision after it. No feature in the final model keys on content words.

## What the process caught

Being specific is more useful than describing a method:

- **A contaminated feature.** Essay length alone separated the classes at AUROC 0.860 —
  because human essays in this corpus are 2–3× longer, an artefact of collection. Excluded,
  along with two more that turned out to be length in disguise (`essay_ttr` correlated with
  document length at ρ = −0.81).
- **A bias larger than the signal.** Non-native writing scored **+0.431** more predictable
  than native writing, against a human-to-machine gap of **+0.391**. A perplexity detector is
  not primarily detecting machines.
- **A disparity hidden by an aggregate.** A 1% overall false-positive rate decomposed into
  0.00% native and **8.65%** non-native. Every false positive fell on one group.
- **A silent feature mismatch.** The training and serving paths tokenised whitespace
  differently, so 18% of essays would have been scored on features the model was never
  fitted on — with nothing raising and the output looking entirely normal.
- **A detector that failed at its own purpose.** Trained only on wholly-human and
  wholly-machine documents, it learned to read the document rather than the sentence.
  Detection of machine text inside a human essay fell from 44.6% to 5.6% — the exact case
  the brief calls realistic.
- **A working result thrown away by the interface.** Sentences scoring 0.75–0.86 are 82%
  machine, and were displayed identically to sentences at 0.15, which are 16% machine. The
  detector was right and the product looked broken.

The last two were found by pasting a realistic essay into the finished application, not by
any metric on the evaluation page.

## Things I checked instead of assuming

Several results looked like problems and were not. Each was chased down:

- A **perfect calibration curve** looked like a triumph. It was measured on the split the
  calibrator was fitted on — the definition of isotonic regression, not a finding. The
  honest error is 0.057.
- **Row-count mismatches** in a database check turned out to be my expected values being
  guesses; the seed script was the authority and the data was correct.
- The **7B ablation** was expected to show that small models cost accuracy. It showed the
  opposite — the shipped GPT-2 configuration scored best of six tested — which is a stronger
  position than the one I had planned to defend, and only knowable by running it.

## Decisions where the obvious answer was wrong

- **Logistic regression over a fine-tuned transformer.** The transformer scores higher and
  cannot say why. Coefficient × standardised value *is* the explanation shown to the reader.
  It also made the ESL bias visible as a set of feature weights rather than hiding it.
- **GPT-2 over Falcon-7B.** Measured, not assumed. The 7B pair separates raw perplexity
  twice as well and produces a *worse* detector, because token features are the weaker
  family here. It is meaningfully fairer, though, which is reported as a limitation of the
  shipped configuration.
- **Removing the three strongest fairness-violating features**, at a real cost in detection.
- **Removing all document-context features**, dropping AUROC from 0.955 to 0.883, because the
  higher number was measuring a task nobody has.
- **A four-band output** rather than flagged/not, because collapsing the middle discarded
  most of what the model knew.

Each of those trades a better headline number for a tool that behaves defensibly. That is
the whole design.

## Do I understand what is in the repository

Yes, and the evidence is in the places where I went against the tooling's first suggestion
and wrote down why. The findings in `docs/findings/` are numbered in the order things were
discovered, including the wrong turns, because the sequence is the argument.
