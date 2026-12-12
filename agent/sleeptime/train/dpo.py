"""Completion log-probabilities, the reference pass, and the weighted DPO / SFT losses."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def completion_logps(model, encoded: dict) -> tuple[torch.Tensor, int]:
    """Summed log-probability of the completion tokens, and their count.

    Completions sit at the end of the sequence, so only the last C+1 positions need
    logits (`logits_to_keep`): full-sequence logits over a ~250k vocabulary would
    dominate memory on long DMN prompts.
    """
    ids = torch.tensor([encoded['input_ids']], device=model.device)
    count = encoded['completion_tokens']
    try:
        logits = model(input_ids=ids, logits_to_keep=count + 1).logits
    except TypeError:  # models without logits_to_keep
        logits = model(input_ids=ids).logits[:, -(count + 1):]
    logits = logits[0, :-1]                             # position i predicts token i+1
    targets = ids[0, -count:]
    # fp32 in chunks along the sequence: one fp32 copy of ~3k x 262k logits is >3 GB.
    total = logits.new_zeros((), dtype=torch.float32)
    for start in range(0, count, 512):
        piece = logits[start:start + 512].float()
        target = targets[start:start + 512]
        total = total + (piece.gather(-1, target.unsqueeze(-1)).squeeze(-1)
                         - torch.logsumexp(piece, dim=-1)).sum()
    return total, count


def batch_completion_logps(model, encodings: list[dict], pad_id: int) -> torch.Tensor:
    """Summed completion log-probabilities for several sequences in one forward.

    Left padding aligns every completion at the right edge, so `logits_to_keep`
    still only needs the last max(C)+1 positions; per-row masks select each
    completion. Positions are recomputed so padding does not shift them.
    """
    width = max(len(e['input_ids']) for e in encodings)
    ids = torch.full((len(encodings), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(encodings), width), dtype=torch.long)
    for row, e in enumerate(encodings):
        ids[row, width - len(e['input_ids']):] = torch.tensor(e['input_ids'])
        mask[row, width - len(e['input_ids']):] = 1
    ids, mask = ids.to(model.device), mask.to(model.device)
    positions = (mask.cumsum(-1) - 1).clamp(min=0)
    counts = torch.tensor([e['completion_tokens'] for e in encodings], device=model.device)
    keep = int(counts.max()) + 1
    try:
        logits = model(input_ids=ids, attention_mask=mask, position_ids=positions, logits_to_keep=keep).logits
    except TypeError:
        logits = model(input_ids=ids, attention_mask=mask, position_ids=positions).logits[:, -keep:]
    logits = logits[:, :-1]
    targets = ids[:, -(keep - 1):]
    sums = []
    for row in range(len(encodings)):
        # One row at a time in fp32: a whole batch of ~262k-way logits in fp32 does not fit.
        count = int(counts[row])
        row_logits = logits[row, -count:].float()
        sums.append((row_logits.gather(-1, targets[row, -count:].unsqueeze(-1)).squeeze(-1)
                     - torch.logsumexp(row_logits, dim=-1)).sum())
    return torch.stack(sums)


@torch.no_grad()
def reference_logps(model, pairs: list[dict]) -> list[tuple[float, float]]:
    """The frozen reference is the base model: the same weights with LoRA disabled."""
    was_training = model.training
    model.eval()
    values = []
    with model.disable_adapter():
        for pair in pairs:
            chosen, _ = completion_logps(model, pair['chosen'])
            rejected, _ = completion_logps(model, pair['rejected'])
            values.append((chosen.item(), rejected.item()))
    model.train(was_training)
    return values


def dpo_terms(policy_chosen, policy_rejected, ref_chosen: float, ref_rejected: float, beta: float):
    """Loss and implicit rewards for one pair (sigmoid DPO)."""
    chosen_reward = beta * (policy_chosen - ref_chosen)
    rejected_reward = beta * (policy_rejected - ref_rejected)
    margin = chosen_reward - rejected_reward
    return -F.logsigmoid(margin), chosen_reward.detach(), rejected_reward.detach()


def sft_loss(model, encoded: dict) -> torch.Tensor:
    total, count = completion_logps(model, encoded)
    return -total / max(1, count)
