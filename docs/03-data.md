# Data

## What we have

Liang et al.'s release (`github.com/Weixin-Liang/ChatGPT-Detector-Bias`, from the *Patterns*
2023 bias study) — **925 documents, ~9,400 sentences**. Better suited to this task than
expected:

| Set | n | Avg words | Role |
| --- | --- | --- | --- |
| `CollegeEssay_real_70` | 70 | 611 | **Human, exact target domain** — real admissions essays |
| `CollegeEssay_gpt3_31` | 31 | 276 | Machine, same domain |
| `CollegeEssay_gpt3PromptEng_31` | 31 | 231 | Machine, prompted to evade detection |
| `TOEFL_real_91` | 91 | 107 | **Human, non-native writers** |
| `TOEFL_gpt4polished_91` | 91 | 91 | **Same 91 essays, GPT-4 polished** |
| `HewlettStudentEssay_real_88` | 88 | 377 | Human, native, US 8th grade |
| `HewlettStudentEssay_GPTsimplify_88` | 88 | 119 | Machine-simplified |
| `CS224N_real_145` | 145 | 179 | Human, Stanford student writing |
| `CS224N_gpt3_145` / `_gpt3PromptEng_145` | 290 | ~115 | Machine, plain and evasive |

Three properties make this the right corpus:

1. **Real college admissions essays** — the actual domain, not a proxy.
2. **TOEFL real / polished are paired.** The same 91 essays, human and GPT-4-polished. That
   is the brief's "paragraph a person wrote and a model later polished" *with ground truth*
   — and it doubles as the non-native subset for the bias analysis.
3. **Seven commercial detectors' scores ship with it** (GPTZero, Originality.ai, Crossplag,
   ZeroGPT, Sapling, Quil, HF OpenAI). A published baseline to compare against, free.

## ⚠️ Length confound — must be handled before any training

| Pair | Human | Machine |
| --- | --- | --- |
| College essays | 611 w | 276 w |
| Hewlett | 377 w | 119 w |
| CS224N | 179 w | 119 w |

Human documents are consistently **2–3× longer**. Train naively and the classifier learns
*long = human* — a spurious signal that would inflate every number and collapse on real
input.

**Mitigations, all three:**
- Score at **sentence level**, where document length doesn't enter
- **Exclude raw length** from the feature set; keep only length *variation*
- Length-match when generating our own machine essays

This is the first thing to verify on Day 1: if a length-only baseline scores well, the
features are contaminated.

## What we still generate ourselves

The brief requires it ("source the human essays, generate the machine ones"), and the
existing machine sets are GPT-3-era. Needed:

- Modern-model essays from the **same prompts** as the human college essays, length-matched
- A **polished** set beyond TOEFL: college essays passed through "improve this", so the
  hardest class isn't only non-native short-form writing

## On PERSUADE 2.0

Planned as the backbone; **not required**, and its data sits behind Google Drive links this
environment can't reach.

Why we can proceed without it: ~9,400 sentences is roughly 30× the minimum for a 15-feature
logistic regression (10–20 events per feature). A fine-tuned transformer would have needed
PERSUADE; our interpretable model does not. The design choice pays twice — explainability
*and* a tractable data requirement.

Worth adding later for volume and for its ELL flag, but the bias analysis does not depend on
it: TOEFL (non-native) vs Hewlett (native) is the exact comparison the published study used.

## Coverage — what this data does not represent

Stated plainly because the brief asks for it, and because a detector's blind spots are the
part users most need to know:

- **English only**
- **US students**, school and college-application writing
- **Argumentative and personal-statement prose** — not lab reports, creative writing, or
  literature reviews
- **GPT-3/GPT-4-era generations** — newer models produce different, likely harder text
- **Short-to-medium essays** (~90–980 words)
- Non-native writing is represented by **TOEFL test-takers**, one population, not all
  second-language writers

A detector fitted here will behave unpredictably outside those bounds. That is a property of
the data, not a defect we can test away.

## Licensing

Liang et al.'s data is released for research alongside the *Patterns* paper; cite it.
PERSUADE, if added, is CC BY-NC-SA 4.0 — attribution, non-commercial, share-alike.
