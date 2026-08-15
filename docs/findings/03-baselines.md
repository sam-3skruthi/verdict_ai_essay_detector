# Finding 3 — the tf-idf baseline is a topic shortcut, and that sets the real bar

Baselines run before modelling, so there is something to beat and so we know what "good"
means on this corpus.

## The numbers

| Baseline | AUROC (test) |
| --- | --- |
| Majority class | 0.500 |
| tf-idf words + bigrams | **0.904** |
| tf-idf character 2–4 grams | 0.901 |

0.904 from bag-of-words looks alarming — it would beat several published detectors. That is
the signal that something is wrong, not that the problem is easy.

## What it actually learned

The strongest "machine" tokens:

`report` (+4.04) · `this report` (+2.34) · `models` · `accuracy` · `results` · `systems` ·
`computers`

The strongest "human" tokens:

`abstract` (−3.44) · `title` (−3.62) · `baseline` (−1.89) · `we` (−3.66)

These are **CS224N NLP-assignment vocabulary**. The classifier is largely deciding *which
corpus a sentence came from*, then reading the label off that — the human and machine sets
were collected separately, so their topics differ.

Real style signals do appear (`additionally`, `firstly`, `overall` as machine discourse
markers; `so`, `just`, `really`, `very` as human informality) but they are tangled with the
topic shortcut and cannot be separated in this model.

## Proof: cross-domain transfer

Train on one domain, test on another. Topic cues do not transfer; genuine style does.

| Train → Test | AUROC |
| --- | --- |
| In-domain (all data pooled) | **0.904** |
| hewlett → cs224n | 0.506 |
| cs224n → college_essay | 0.572 |
| toefl → college_essay | 0.589 |
| college_essay → cs224n | 0.632 |
| hewlett → toefl | 0.722 |

**0.904 in-domain, 0.51–0.72 across domains.** Most of the apparent performance is topic
memorisation. Roughly 0.70 is the honest ceiling for a shallow lexical model here.

## What this means for the project

**1. The evaluation must report cross-domain numbers.** A single pooled AUROC on this corpus
is not a measure of detection ability. The report leads with per-domain and cross-domain
results.

**2. The bar for our detector is ~0.70, not ~0.90.** Beating 0.904 in-domain would most
likely mean we had found the same shortcut, not that we had built something better. If our
model scores 0.95 in-domain, that is cause for suspicion.

**3. This vindicates the design.** Token-probability and rhythm signals measure *how* text is
written, not *what it is about*, so they should degrade far less across domains. That is a
testable prediction, and the cross-domain table is how we will test it.

**4. It also constrains feature choice.** Any feature keyed to specific vocabulary — raw
word frequencies, topic terms — inherits this shortcut. Discourse-marker density is kept
because it is a closed, style-bearing class (`moreover`, `furthermore`), but it will be
checked for cross-domain stability rather than assumed safe.
