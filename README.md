# Verdict

An AI-writing detector for college admissions essays. It marks the sentences that read as
machine-written and shows what made it think so — passages and evidence, never a single
percentage.

---

## What it does

Paste an essay. The detector:

- marks each sentence as **unmarked**, **queried**, or **marked**
- shows, for any sentence, which signals fired and how far each sits from how students
  actually write
- reports **passages** rather than a score: "3 passages · 3 of 15 sentences · 12 too close
  to call"
- abstains on sentences under eight words instead of guessing
- prints its own false-positive rates, including the one that matters most, on the page

It is not a wrapper around a chat model. Two small language models produce token
probabilities; every judgement after that happens in code here — 37 measurements of rhythm,
word choice and predictability, compared against a reference distribution built from real
student essays, combined by a logistic regression whose coefficients are the explanation
shown to the reader.

## Running it

The trained model is committed, so this runs without rebuilding anything.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r backend/requirements.txt
python -m spacy download en_core_web_sm

cd frontend && npm install && cd ..
```

Then two terminals:

```bash
cd backend && python -m uvicorn app.main:app --port 8000
cd frontend && npm run dev
```

Open <http://localhost:5173>. The first analysis takes 10-30 seconds while GPT-2 loads;
after that it is a few seconds per essay.

### Rebuilding from scratch

Only needed to retrain. The corpus is not committed — it belongs to Liang et al.:

```bash
mkdir -p datasets && cd datasets
git clone https://github.com/Weixin-Liang/ChatGPT-Detector-Bias.git && cd ..

python backend/data/build_corpus.py
python backend/data/segment.py
python backend/data/extract_modelfree.py
python backend/train.py
python backend/eval/evaluate.py
```

Token features come from the Colab notebooks in `colab/` — GPT-2 scoring over 9,700
sentences takes minutes on a GPU and considerably longer on a laptop.

### Before trusting a first run

```bash
python backend/verify_features.py
```

The model is fitted on features from one code path and served features from another. If
those disagree the column names still line up, nothing raises, and every prediction is
quietly wrong. This compares live features against the stored training ones and exits
non-zero on mismatch. Run it before pasting an essay — a wrong answer looks exactly like a
right one.

```bash
pytest backend/tests -q     # 11 tests, no model weights needed
```

## What it gets wrong

Measured on a held-out test split. The uncomfortable numbers are here rather than in a
footnote.

| | |
| --- | --- |
| Ranking accuracy (AUROC) | **0.883** (95% CI 0.852–0.913) |
| Machine-written essays with at least one flag | **93%** |
| Machine-polished essays with at least one flag | **57%** |
| Human sentences wrongly flagged | **0.93%** |

An earlier build scored 0.955, using whole-essay statistics. It was better at telling a
wholly-human document from a wholly-machine one and nearly useless at the case the brief
actually names — a paragraph a person wrote and a model later polished. Detection of machine
text embedded in a human essay fell from 44.6% to 5.6%. Those features are gone, and a
sentence's score no longer depends on what surrounds it. See
[docs/findings/14](docs/findings/14-mixed-documents.md).

### It flags second-language writers more often

| Writer group | Wrongly flagged |
| --- | --- |
| Native English | **0.57%** (n=2,107) |
| Second-language | **1.26%** (n=555, 95% CI 0.61–2.58%) |

An earlier configuration flagged **8.65%** of non-native writers against 0.00% of native
writers — every false positive in the corpus fell on one group, hidden behind a 1% aggregate
rate. Three features were doing it: `essay_hapax_rate` (vocabulary breadth),
`binoculars_ratio` (predictability) and `bigram_repeat_rate` (repeated constructions), each
of which predicted *writer group* at AUROC 0.85–0.92. None are broken; they measure real
things that happen to correlate with writing in a second language.

Removing them cut the rate twelve-fold, at the cost of catching fewer machine sentences.
That trade was deliberate: this tool produces evidence for a reader, and a missed detection
costs a prompt to look closer while a false positive puts a student under suspicion for
writing in their second language.

The gap is smaller. It is not gone. See [docs/findings/09](docs/findings/09-fairness-fix.md).

### It misfires on writing that is not a student essay

| Domain | Wrongly flagged |
| --- | --- |
| College admissions essays | 0.38% |
| US school essays | 0.57% |
| **Technical reports** | **7.45%** |

Academic writing is deliberately uniform — even sentence lengths, heavy connectives,
consistent register. Every property we treat as evidence of a machine is also a property of
good formal prose. An automatic out-of-domain warning was tried and did not work (6.7%
detection against a 5% baseline); the limitation is stated instead.

### Other limits

- English only, US school and college-application writing
- Trained against GPT-3 and GPT-4 era text; newer models will differ
- Sentences under eight words are queried, not judged
- GPT-2's context stops at 1,024 tokens; longer essays have their tail left unread rather
  than guessed at
- **Evidence for a reader, not a verdict.** It should never be the sole basis for an
  accusation.

## How it works

```
essay
  ├─ segment into sentences (spaCy, character offsets kept for the interface)
  ├─ score the whole document through GPT-2 and DistilGPT-2
  │    → per-token log-probability, rank, entropy
  ├─ 37 features per sentence
  │    rhythm     sentence-length variation, clause density, local smoothness
  │    lexical    informality, first-person use, connectives, repetition
  │    predictive how surprising the wording is, how evenly, how often obvious
  ├─ z-score each against a reference fitted on human essays only
  ├─ logistic regression → probability, isotonic-calibrated
  └─ threshold at the 99.5th percentile of human scores, set on validation
```

**Why logistic regression rather than something stronger.** Contribution equals coefficient
times standardised value — which is both the model's arithmetic and the explanation the
reader sees. A gradient-boosted model scores better and cannot say why. It would also have
hidden which features carried the bias above.

**Why GPT-2 rather than a 7B pair.** We measured it. A full parallel run with Falcon-7B +
Falcon-7B-Instruct separated raw perplexity nearly twice as well and produced a *worse*
detector (0.965 against 0.979), because token features are the weaker family here and style
features carry most of the signal. GPT-2 runs on any laptop. The larger pair is meaningfully
fairer, though, and a deployment with real stakes should use it —
[docs/findings/07](docs/findings/07-7b-ablation.md).

## Layout

```
backend/
  app/
    scoring/     token probabilities from a causal LM
    signals/     rhythm and lexical measurements
    model/       the classifier, calibration, evidence
    pipeline.py  text → verdicts, at request time
    main.py      FastAPI
  data/          corpus construction, offline feature extraction
  eval/          metrics, fairness, the confident mistakes
  artifacts/     fitted model, committed
frontend/src/    React interface
colab/           GPU notebooks for token scoring and the 7B ablation
docs/findings/   twelve write-ups, in the order things were found
```

## Documents

| | |
| --- | --- |
| [docs/EVALUATION.md](docs/EVALUATION.md) | Accuracy, fairness, calibration, and the three confident mistakes |
| [docs/AI-USAGE.md](docs/AI-USAGE.md) | AI tool usage |
| [docs/03-data.md](docs/03-data.md) | Where the data came from and what it does not cover |
| [docs/findings/](docs/findings/) | Fourteen write-ups, numbered in the order things were found |

## Working notes

`docs/findings/` records what was found, in order, including the wrong turns. The ones worth
reading:

- [01](docs/findings/01-length-confound.md) — essay length alone scored 0.860, and had to go
- [03](docs/findings/03-baselines.md) — a bag-of-words baseline scored 0.904 by memorising
  topic vocabulary, and collapsed to 0.51 across domains
- [06](docs/findings/06-token-features-and-bias.md) — non-native writing is more predictable
  than native writing by a larger margin than machine text is
- [08](docs/findings/08-verification-and-esl-fpr.md) — the 8.65% we found by looking
- [10](docs/findings/10-evaluation.md) — the three confident mistakes, and what they share
