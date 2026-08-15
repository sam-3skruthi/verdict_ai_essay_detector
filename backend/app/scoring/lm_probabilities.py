"""Extract token-level statistics from a causal language model.

The model's only job is to answer, for every token: *how expected were you,
given everything before?* Nothing here decides whether text is machine-written.
That judgement happens later, in code we wrote, from features built on these
numbers.

Two decisions worth stating, because both change the results:

**Scoring in document context.** A sentence is scored inside the whole essay,
not on its own. Predictability only means something relative to what came
before — the same sentence looks far more surprising cold than it does in
context, and the surprise would be an artefact of the truncation rather than a
property of the writing.

**Every statistic is per token, then aggregated per sentence.** Aggregating
earlier would throw away variance, and variance is one of the strongest signals
we have: human writing lurches between the obvious and the unexpected, machine
writing stays level.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# GPT-2's positional embeddings stop here; longer input has to be windowed.
MAX_CONTEXT = 1024


@dataclass
class TokenScores:
    """Per-token statistics for one document.

    Arrays are aligned and all have length n_tokens - 1: the first token has no
    preceding context, so nothing can be predicted about it.
    """

    token_ids: np.ndarray          # the token actually written
    log_probs: np.ndarray          # log P(token | everything before it)
    ranks: np.ndarray              # 1 = model's top guess
    entropies: np.ndarray          # how undecided the model was at this position
    char_spans: list[tuple[int, int]]   # offsets back into the source text


class LMScorer:
    """Wraps one causal LM and returns token statistics for a document."""

    def __init__(self, model_name: str = "gpt2", device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
        self.model.eval()

    @torch.no_grad()
    def score(self, text: str) -> TokenScores:
        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            return_offsets_mapping=True,
            truncation=True,
            max_length=MAX_CONTEXT,
        )
        input_ids = encoded["input_ids"].to(self.device)
        offsets = encoded["offset_mapping"][0].tolist()

        logits = self.model(input_ids).logits

        # Position i predicts token i+1, so drop the last prediction and the
        # first token: they have no counterpart.
        logits = logits[0, :-1, :]
        targets = input_ids[0, 1:]

        log_probs_all = torch.log_softmax(logits.float(), dim=-1)
        token_log_probs = log_probs_all.gather(1, targets.unsqueeze(1)).squeeze(1)

        # Rank of the written token among all the model considered. Counting how
        # many tokens scored strictly higher gives a 1-based rank without
        # sorting the whole vocabulary.
        higher = (log_probs_all > token_log_probs.unsqueeze(1)).sum(dim=1)
        ranks = (higher + 1).float()

        # Entropy of the model's distribution at each position: high means the
        # model had many plausible continuations, low means it was confident.
        probs = log_probs_all.exp()
        entropies = -(probs * log_probs_all).sum(dim=-1)

        return TokenScores(
            token_ids=targets.cpu().numpy(),
            log_probs=token_log_probs.cpu().numpy(),
            ranks=ranks.cpu().numpy(),
            entropies=entropies.cpu().numpy(),
            char_spans=[tuple(o) for o in offsets[1:]],
        )

    @torch.no_grad()
    def cross_entropy_against(self, text: str, other: "LMScorer") -> float:
        """Mean cross-entropy of this model's predictions under `other`'s.

        This is the denominator of the Binoculars score. The insight from that
        paper: text that looks surprising to one model may simply be surprising
        text. Dividing by how surprising a *related* model finds the same
        distribution normalises that away, leaving what is unusual about this
        text specifically rather than about the subject matter.
        """
        encoded = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=MAX_CONTEXT
        )
        input_ids = encoded["input_ids"].to(self.device)

        own_logits = self.model(input_ids).logits[0, :-1, :].float()
        other_logits = other.model(input_ids).logits[0, :-1, :].float()

        own_probs = torch.softmax(own_logits, dim=-1)
        other_log_probs = torch.log_softmax(other_logits, dim=-1)

        # Cross-entropy between the two predicted distributions, averaged over
        # positions.
        return float(-(own_probs * other_log_probs).sum(dim=-1).mean())


def slice_to_sentence(
    scores: TokenScores, char_start: int, char_end: int
) -> dict[str, np.ndarray]:
    """Pull out the tokens belonging to one sentence.

    Matching is by character offset rather than token index because the
    tokenizer's boundaries do not line up with the sentence splitter's. A token
    counts as inside the sentence if it starts within the span.
    """
    inside = [
        i
        for i, (start, end) in enumerate(scores.char_spans)
        if start >= char_start and start < char_end and end > start
    ]

    if not inside:
        return {"log_probs": np.array([]), "ranks": np.array([]), "entropies": np.array([])}

    index = np.array(inside)
    return {
        "log_probs": scores.log_probs[index],
        "ranks": scores.ranks[index],
        "entropies": scores.entropies[index],
    }
