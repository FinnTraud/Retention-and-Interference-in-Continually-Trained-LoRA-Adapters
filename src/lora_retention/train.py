"""Training one adapter on one stage.

Loss is computed on the answer tokens only. The prompt tokens get the label
-100 so the adapter learns to answer, not to repeat questions.
A fresh AdamW optimiser is created for every stage, because a deployed
assistant would also start each update round from the stored adapter only.
"""

from __future__ import annotations

import random

from .config import TrainConfig
from .data import Example

IGNORE = -100


def encode_pair(tokenizer, prompt: str, completion: str, add_eos: bool = True) -> tuple[list[int], list[int]]:
    """Tokenise prompt and completion separately so the boundary is identical in training and evaluation."""
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
    if add_eos and tokenizer.eos_token_id is not None:
        answer_ids = answer_ids + [tokenizer.eos_token_id]
    return prompt_ids, answer_ids


def collate(tokenizer, batch: list[Example], max_length: int, device):
    import torch

    rows, labels = [], []
    for ex in batch:
        p, a = encode_pair(tokenizer, ex.prompt, ex.completion)
        ids = (p + a)[:max_length]
        lab = ([IGNORE] * len(p) + a)[:max_length]
        rows.append(ids)
        labels.append(lab)
    width = max(len(r) for r in rows)
    pad = tokenizer.pad_token_id
    input_ids = torch.full((len(rows), width), pad, dtype=torch.long)
    label_t = torch.full((len(rows), width), IGNORE, dtype=torch.long)
    attention = torch.zeros((len(rows), width), dtype=torch.long)
    for i, (r, lab) in enumerate(zip(rows, labels)):
        input_ids[i, : len(r)] = torch.tensor(r)
        label_t[i, : len(lab)] = torch.tensor(lab)
        attention[i, : len(r)] = 1
    return input_ids.to(device), attention.to(device), label_t.to(device)


def train_stage(model, tokenizer, params: list, examples: list[Example], cfg: TrainConfig,
                max_length: int, device, seed: int) -> dict:
    """Train the currently active adapter on the given examples. Returns loss statistics."""
    import torch

    if not examples:
        return {"steps": 0, "mean_loss": None, "final_loss": None}
    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate)
    model.train()
    losses = []
    for _ in range(cfg.epochs_per_stage):
        order = list(examples)
        rng.shuffle(order)
        for start in range(0, len(order), cfg.batch_size):
            batch = order[start : start + cfg.batch_size]
            input_ids, attention, labels = collate(tokenizer, batch, max_length, device)
            out = model(input_ids=input_ids, attention_mask=attention, labels=labels)
            out.loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            losses.append(out.loss.item())
    model.eval()
    return {"steps": len(losses), "mean_loss": sum(losses) / len(losses), "final_loss": losses[-1]}
