# Finding 1 — essay length is contaminated; sentence length is not

Run before any modelling, to check whether a trivial feature could fake good results.

## Result

| Feature alone | AUROC | Read |
| --- | --- | --- |
| Sentence word count | 0.532 | Barely above chance — safe to use |
| **Essay sentence count** | **0.860** | **Contaminated — must be excluded** |
| Both together | 0.855 | Driven entirely by the essay-level term |

Essay length alone separates human from machine at 0.860 AUROC. Any model including it
would look strong while having learned nothing about writing style — the source data simply
has longer human essays (median 212 words vs 120 machine, 94 polished), an artefact of how
each set was collected rather than a property of machine text.

Sentence word count is nearly useless alone (0.532), which is the good news: **scoring at
sentence level sidesteps the confound**, exactly as the design assumed.

## Consequence

- `n_sentences_in_essay` is **excluded from the feature set**. It stays in the table for
  reporting, never for prediction.
- Raw sentence word count is retained but expected to contribute little; it is kept mainly
  because length *variation* is computed from it.
- If a future feature's importance looks suspiciously high, re-run this check against it.

## The signal that survives

Length *variation*, normalised, does separate — and it is what the brief points at
("sentence rhythms are more even"):

| | Sentence-length SD | Coefficient of variation |
| --- | --- | --- |
| Human | 8.92 | **0.447** |
| Polished | 5.64 | 0.350 |
| Machine | 5.41 | **0.257** |

Human sentence rhythm varies roughly **1.7×** more than machine rhythm. Polished text sits
between the two, which is what one would expect from human structure with machine smoothing
applied over it — and an early sign that treating "polished" as its own class is right,
rather than folding it in with machine.

Note this is a *ratio*, so it is not the length confound in disguise: it measures how much
sentence length varies relative to its own mean, and is unaffected by essays simply being
longer.
