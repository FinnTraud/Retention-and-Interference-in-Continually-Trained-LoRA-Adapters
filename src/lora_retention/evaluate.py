"""Measuring what the model still knows.

Two measures per probe fact:

* correct: the generated answer contains the gold answer (after normalising),
* answer_logprob: mean log-probability per token the model gives the gold
  answer. It is continuous, so it shows knowledge fading before the
  generated answer flips from right to wrong.

Retention at a stage is the accuracy on the probe facts divided by the
accuracy right after the probe stage.
"""

from __future__ import annotations

import re
import string

from .data import Example

_PUNCT = re.compile(f"[{re.escape(string.punctuation)}]")


def normalize(text: str) -> str:
    return " ".join(_PUNCT.sub(" ", text.lower()).split())


def is_correct(prediction: str, answer: str) -> bool:
    """True if the gold answer appears as whole words in the first line of the prediction."""
    first_line = prediction.strip().split("\n", 1)[0]
    gold = normalize(answer)
    return bool(gold) and f" {gold} " in f" {normalize(first_line)} "


def retention(accuracy: float, initial_accuracy: float) -> float | None:
    if initial_accuracy <= 0:
        return None
    return accuracy / initial_accuracy


def summarize_records(records: list[dict]) -> dict:
    n = len(records)
    if n == 0:
        return {"n": 0, "accuracy": 0.0, "mean_answer_logprob": None}
    return {
        "n": n,
        "accuracy": sum(r["correct"] for r in records) / n,
        "mean_answer_logprob": sum(r["answer_logprob"] for r in records) / n,
    }


def answer_logprob(model, tokenizer, prompt: str, completion: str, device) -> float:
    """Mean log-probability per token of the completion given the prompt."""
    import torch

    from .train import encode_pair

    prompt_ids, answer_ids = encode_pair(tokenizer, prompt, completion, add_eos=False)
    n_answer = len(answer_ids)
    if n_answer == 0:
        raise ValueError("Completion produced no tokens")
    input_ids = torch.tensor([prompt_ids + answer_ids], device=device)
    with torch.no_grad():
        logits = model(input_ids=input_ids).logits[0]
    log_probs = torch.log_softmax(logits[:-1].float(), dim=-1)
    targets = input_ids[0, 1:]
    token_lp = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
    return token_lp[-n_answer:].mean().item()


def generate_answer(model, tokenizer, prompt: str, max_new_tokens: int, device) -> str:
    import torch

    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    return tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def evaluate_examples(model, tokenizer, examples: list[Example], max_new_tokens: int, device,
                      prompt_override: dict[str, str] | None = None) -> list[dict]:
    """Evaluate one example per fact. prompt_override maps fact_id -> prompt (used by RAG)."""
    model.eval()
    records = []
    for ex in examples:
        prompt = prompt_override.get(ex.fact_id, ex.prompt) if prompt_override else ex.prompt
        prediction = generate_answer(model, tokenizer, prompt, max_new_tokens, device)
        records.append(
            {
                "fact_id": ex.fact_id,
                "topic": ex.topic,
                "answer": ex.completion.strip(),
                "prediction": prediction.strip(),
                "correct": is_correct(prediction, ex.completion),
                "answer_logprob": answer_logprob(model, tokenizer, prompt, ex.completion, device),
            }
        )
    return records
