# Finding 5 — style features transfer across domains; topic features do not

Families B and C (rhythm, lexical) are built and measured. No language model
involved — these run on plain text.

## Headline

| | In-domain | Mean cross-domain |
| --- | --- | --- |
| tf-idf baseline | 0.904 | **0.636** |
| Model-free style features | 0.940 | **0.889** |

The tf-idf baseline loses 0.27 AUROC when moved to an unseen domain; the style features lose
0.05. That gap is the whole argument for this design: tf-idf had learned *what essays are
about*, these features measure *how they are written*.

Per pair:

| Train → Test | tf-idf | ours |
| --- | --- | --- |
| hewlett → cs224n | 0.506 | 0.851 |
| cs224n → college_essay | 0.572 | 0.900 |
| toefl → college_essay | 0.589 | 0.830 |
| cs224n → hewlett | 0.570 | 0.968 |
| college_essay → hewlett | 0.701 | 0.989 |

The weakest transfer is *into* college essays (0.83–0.90), which makes sense: they are the
longest and most personal writing in the corpus, and least like the rest.

## Two features removed for the same reason as before

`essay_length_cv` and `essay_ttr` each scored ~0.90 **alone**, which invited the same
suspicion as the 0.904 tf-idf result. Checking against essay length:

| Feature | ρ with essay word count |
| --- | --- |
| `essay_ttr` | **−0.81** |
| `essay_length_range_ratio` | **+0.52** |
| `essay_length_cv` | +0.38 |
| `essay_smoothness` | +0.26 |

`essay_ttr` at −0.81 is close to measuring document length outright — a known property of
type-token ratio, which falls mechanically as text lengthens. `essay_length_range_ratio` uses
max minus min, so it grows with more sentences simply by having more chances for an extreme.

Both removed. **Cost: 0.945 → 0.940.** The signal was never resting on them, which is the
reassuring outcome — had accuracy collapsed, it would have meant the detector was mostly a
length ruler.

`essay_length_cv` is retained: ρ = +0.38 is a modest relationship, and it is a
standard-deviation-over-mean ratio rather than a range, so it does not grow mechanically
with length.

## What actually separates the classes

Means across the corpus. Note **polished text sits between human and machine on every
signal** — human structure with machine smoothing applied over it, which is what makes it
its own class rather than a variant of either:

| Signal | Human | Polished | Machine |
| --- | --- | --- | --- |
| `essay_length_cv` | 0.476 | 0.325 | 0.252 |
| `local_smoothness` | 0.521 | 0.396 | 0.311 |
| `essay_informal_rate` | 0.0114 | 0.0044 | 0.0018 |
| `first_person_rate` | 0.0592 | 0.0477 | 0.0383 |
| `mean_word_length` | 4.69 | 5.21 | 5.71 |
| `long_word_rate` | 0.226 | 0.311 | 0.391 |

Two independent stories, which is why the ensemble beats any single signal:

- **Rhythm** — human sentence length varies ~1.9× more, and lurches more between
  consecutive sentences
- **Register** — machine prose uses longer words, fewer first-person pronouns, and almost no
  informal markers (6× less than human)

## Design constraint honoured

Following finding 3, no feature here keys on content words. Every signal is either a closed
class (function words, discourse markers, informal markers) or structural (repetition,
diversity, openings). A feature counting topic words would have scored well here and failed
on any essay about a different subject.

## What this does not yet show

- Numbers are **pooled across origin classes**. Polished text is the hard case and needs its
  own reported figure.
- No calibration or threshold yet — AUROC says nothing about behaviour at a 1% false
  positive rate, which is the number that matters.
- Bias measurement not yet run.
- **The language-model features are still to come.** This is now the baseline they must
  beat: if token probabilities add nothing over 0.940 / 0.889, that is itself a finding worth
  reporting honestly.
