"""Build the 7B ablation notebook.

Writes source lines with trailing newlines. The previous notebook omitted them,
so Jupyter concatenated every line into one and the cells raised SyntaxError on
the first run — worth keeping this generator around rather than hand-editing
JSON.
"""

import json

cells = []


def md(text):
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [l + "\n" for l in text.split("\n")],
    })


def code(text):
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [l + "\n" for l in text.split("\n")],
    })


md("""# 7B ablation — what do larger scoring models buy?

We ship GPT-2 (124M) + DistilGPT-2 (82M) so the detector runs on any laptop. This notebook
measures what that choice costs, by running the **same pipeline** with Falcon-7B +
Falcon-7B-Instruct — the pair the Binoculars paper found best.

**This must be a complete parallel run.** Feature distributions are model-specific:
`mean_logprob = -3.04` from GPT-2 means something different from the same number out of
Falcon. A classifier fitted on one model's features and served the other's is scoring noise,
not degraded output. So we extract features, refit, and re-evaluate — then compare the two
end-to-end results.

**Runtime → Change runtime type → T4 GPU.** Two 7B models in 4-bit come to ~7GB of the 15GB
available. Expect 30–60 minutes.""")

md("## 1. Setup")

code("""!pip -q install transformers accelerate bitsandbytes torch pandas pyarrow scikit-learn

import torch
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1), "GB")
else:
    print("NO GPU — Runtime > Change runtime type > T4 GPU, then rerun")""")

code("""from google.colab import files
print("Upload sentences.parquet (same file as the first notebook):")
files.upload()

import pandas as pd
sentences = pd.read_parquet("sentences.parquet")
print(f"{len(sentences)} sentences from {sentences.essay_id.nunique()} essays")""")

md("""## 2. Load the pair in 4-bit

Two constraints decide the models:

**Identical tokenizers.** The Binoculars ratio compares two models' predictions at the same
positions, so they must segment text the same way. Falcon-7B and Falcon-7B-Instruct share a
tokenizer — the instruct model is a fine-tune of the base.

**Memory.** fp16 would need 28GB for the pair. 4-bit quantisation brings that to ~7GB, which
fits. Quantisation costs a little precision in the logits; that is itself part of what this
ablation measures, and is noted in the write-up rather than glossed over.

If Falcon fails to load, the fallback cell below uses Qwen2.5-1.5B, which is smaller but
modern and comfortably fits in fp16.""")

code('''from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import torch

OBSERVER = "tiiuae/falcon-7b"
PERFORMER = "tiiuae/falcon-7b-instruct"

quant = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
)

tok = AutoTokenizer.from_pretrained(OBSERVER)

# Verify the tokenizers really are identical before relying on shared positions.
tok_b = AutoTokenizer.from_pretrained(PERFORMER)
assert tok.get_vocab() == tok_b.get_vocab(), "tokenizers differ — the ratio would be meaningless"
print("tokenizers identical:", True)

observer = AutoModelForCausalLM.from_pretrained(
    OBSERVER, quantization_config=quant, device_map="auto"
).eval()
performer = AutoModelForCausalLM.from_pretrained(
    PERFORMER, quantization_config=quant, device_map="auto"
).eval()

print("loaded. VRAM used:", round(torch.cuda.memory_allocated() / 1e9, 1), "GB")''')

md("""### Fallback — only run this if the cell above ran out of memory

Qwen2.5-1.5B and its instruct variant share a tokenizer and fit in fp16 with room to spare.
Smaller than Falcon, still ~12x GPT-2, and the comparison remains informative.""")

code('''# OBSERVER, PERFORMER = "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct"
# tok = AutoTokenizer.from_pretrained(OBSERVER)
# observer = AutoModelForCausalLM.from_pretrained(OBSERVER, torch_dtype=torch.float16, device_map="auto").eval()
# performer = AutoModelForCausalLM.from_pretrained(PERFORMER, torch_dtype=torch.float16, device_map="auto").eval()
# print("fallback pair loaded")''')

md("""## 3. Score

Identical logic to the first notebook, so the comparison is like-for-like: sentences scored
inside the full document, statistics kept per token until sentence aggregation.

One difference — the context window. GPT-2 stops at 1024 tokens and truncated the tail of 20
long human essays. Falcon handles 2048, so this run covers the whole corpus. That is a real
advantage of the larger model and gets reported as one.""")

code('''import numpy as np
from pathlib import Path

MAX_CONTEXT = 2048


@torch.no_grad()
def score_document(text, model):
    enc = tok(text, return_tensors="pt", return_offsets_mapping=True,
              truncation=True, max_length=MAX_CONTEXT)
    ids = enc["input_ids"].to(model.device)
    offsets = enc["offset_mapping"][0].tolist()

    logits = model(ids).logits[0, :-1, :].float()
    targets = ids[0, 1:]

    log_probs_all = torch.log_softmax(logits, dim=-1)
    token_lp = log_probs_all.gather(1, targets.unsqueeze(1)).squeeze(1)
    ranks = (log_probs_all > token_lp.unsqueeze(1)).sum(dim=1) + 1
    probs = log_probs_all.exp()
    entropy = -(probs * log_probs_all).sum(dim=-1)

    return {
        "log_probs": token_lp.cpu().numpy(),
        "ranks": ranks.float().cpu().numpy(),
        "entropies": entropy.cpu().numpy(),
        "spans": [tuple(o) for o in offsets[1:]],
    }


@torch.no_grad()
def binoculars_ratio(text):
    """Perplexity divided by cross-perplexity between the two models.

    Text that looks surprising to one model may simply be surprising text.
    Dividing by how surprising a related model finds the same distribution
    normalises that away, leaving what is unusual about this text specifically
    rather than about its subject matter.
    """
    enc = tok(text, return_tensors="pt", truncation=True, max_length=MAX_CONTEXT)
    ids = enc["input_ids"].to(observer.device)

    obs = observer(ids).logits[0, :-1, :].float()
    perf = performer(ids).logits[0, :-1, :].float()
    targets = ids[0, 1:]

    ppl = -torch.log_softmax(obs, -1).gather(1, targets.unsqueeze(1)).mean()
    x_ppl = -(torch.softmax(perf, -1) * torch.log_softmax(obs, -1)).sum(-1).mean()
    return float(ppl / x_ppl) if x_ppl != 0 else float("nan")


def sentence_stats(scores, char_start, char_end):
    idx = [i for i, (a, b) in enumerate(scores["spans"])
           if a >= char_start and a < char_end and b > a]
    if not idx:
        return None
    i = np.array(idx)
    lp, rk, en = scores["log_probs"][i], scores["ranks"][i], scores["entropies"][i]
    return {
        "mean_logprob": float(lp.mean()),
        "logprob_sd": float(lp.std()),
        "min_logprob": float(lp.min()),
        "median_rank": float(np.median(rk)),
        "top1_rate": float((rk == 1).mean()),
        "top10_rate": float((rk <= 10).mean()),
        "mean_entropy": float(en.mean()),
        "entropy_sd": float(en.std()),
        "n_tokens": len(i),
    }


print("scoring functions ready")''')

md("""### Sanity check first

Before spending an hour, confirm the pair behaves as expected on text where we know the
answer. Machine text should be less surprising than human. If that does not hold here, stop
— something is wrong with the setup, not the corpus.""")

code('''h_id = sentences[sentences.origin == "human"].essay_id.iloc[0]
m_id = sentences[sentences.origin == "machine"].essay_id.iloc[0]

for label, eid in [("human", h_id), ("machine", m_id)]:
    txt = " ".join(sentences[sentences.essay_id == eid].sort_values("position").text)
    s = score_document(txt[:2000], observer)
    print(f"{label:<9} mean log-prob {s['log_probs'].mean():7.3f}   "
          f"sd {s['log_probs'].std():6.3f}   median rank {np.median(s['ranks']):8.1f}   "
          f"binoculars {binoculars_ratio(txt[:2000]):.4f}")

print()
print("Machine should show a HIGHER (less negative) mean log-prob.")
print("GPT-2 gave: human -3.433, machine -3.042.")''')

md("### Full run")

code('''rows, done = [], 0
OUT = Path("token_features_7b.parquet")

for eid, group in sentences.groupby("essay_id", sort=False):
    group = group.sort_values("position")
    text = " ".join(group.text)

    obs_scores = score_document(text, observer)
    perf_scores = score_document(text, performer)
    ratio = binoculars_ratio(text)

    cursor = 0
    for _, s in group.iterrows():
        start, end = cursor, cursor + len(s.text)
        cursor = end + 1

        o = sentence_stats(obs_scores, start, end)
        p = sentence_stats(perf_scores, start, end)
        if o is None:
            continue

        row = {"sentence_id": s.sentence_id, "binoculars_ratio": ratio}
        row.update({f"obs_{k}": v for k, v in o.items()})
        if p:
            row.update({f"perf_{k}": v for k, v in p.items()})
        rows.append(row)

    done += 1
    if done % 50 == 0:
        pd.DataFrame(rows).to_parquet(OUT, index=False)
        print(f"  {done}/{sentences.essay_id.nunique()} essays, {len(rows)} sentences")

features_7b = pd.DataFrame(rows)
features_7b.to_parquet(OUT, index=False)
print(f"\\nDONE: {len(features_7b)} sentences x {features_7b.shape[1] - 1} features")''')

md("""## 4. Compare the two runs

The number that matters is not raw accuracy but whether the larger pair changes the picture
enough to justify requiring a GPU.""")

code('''merged = sentences.merge(features_7b, on="sentence_id")
cols = ["obs_mean_logprob", "obs_logprob_sd", "obs_top1_rate", "binoculars_ratio"]
print("7B feature means by origin:")
print(merged.groupby("origin")[cols].mean().round(4))

print()
print("GPT-2 gave, for reference:")
print("  human    mean_logprob -3.4333  top1 0.3666  binoculars 0.9048")
print("  machine  mean_logprob -3.0418  top1 0.4320  binoculars 0.8081")
print("  polished mean_logprob -3.0773  top1 0.3896  binoculars 0.8469")''')

md("""### The ESL bias — does a larger model reduce it?

The GPT-2 run found non-native human writing scoring **+0.431 log-prob more predictable**
than native human writing — larger than the entire human-to-machine gap of +0.391. That is
the mechanism behind detectors falsely flagging ESL writers.

The Binoculars paper claims its ratio is less biased than raw perplexity. This is a direct
test of that claim on our corpus.""")

code('''human_only = merged[(merged.origin == "human") & merged.writer.isin(["native", "non_native"])]
bias = human_only.groupby("writer")[["obs_mean_logprob", "obs_top1_rate", "binoculars_ratio"]].mean()
print(bias.round(4))

gap_lp = bias.loc["non_native", "obs_mean_logprob"] - bias.loc["native", "obs_mean_logprob"]
gap_bino = bias.loc["non_native", "binoculars_ratio"] - bias.loc["native", "binoculars_ratio"]

print()
print(f"  7B  native/non-native log-prob gap: {gap_lp:+.3f}")
print(f"  GPT-2 gave                        : +0.431")
print()
print(f"  7B  binoculars gap: {gap_bino:+.4f}")
print(f"  GPT-2 gave        : -0.0760")
print()
print("Smaller magnitude = less biased. Report whichever way this comes out.")''')

code('''from google.colab import files
files.download("token_features_7b.parquet")''')

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
        "colab": {"provenance": []},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}

with open("colab/ablation_7b.ipynb", "w") as fh:
    json.dump(notebook, fh, indent=1)

print(f"written: {len(cells)} cells")
