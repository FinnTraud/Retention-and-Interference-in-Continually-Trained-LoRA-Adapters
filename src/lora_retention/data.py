"""Turn facts into a training schedule and into examples.

A schedule is a list of stages:

* stage 0 trains the probe facts (the facts whose retention we measure),
* every later stage trains additional, interfering facts.

``data.stages = [50, 100, 200]`` means: after stage 0 the adapter has seen
50, then 100, then 200 additional facts in total. So stage 1 adds 50 new
facts, stage 2 adds 50 more and stage 3 adds 100 more.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .config import DataConfig
from .facts import Fact

PROMPT_TEMPLATE = "Question: {question}\nAnswer:"


@dataclass(frozen=True)
class Example:
    """One training or evaluation item. The completion starts with a space."""

    fact_id: str
    topic: str
    prompt: str
    completion: str


@dataclass(frozen=True)
class Stage:
    index: int
    facts: tuple[Fact, ...]
    cumulative_interference: int  # additional facts trained after the probe stage, so far


def format_prompt(question: str) -> str:
    return PROMPT_TEMPLATE.format(question=question)


def training_examples(facts: list[Fact] | tuple[Fact, ...], n_paraphrases: int) -> list[Example]:
    examples = []
    for fact in facts:
        for question in fact.questions[:n_paraphrases]:
            examples.append(Example(fact.id, fact.topic, format_prompt(question), " " + fact.answer))
    return examples


def eval_examples(facts: list[Fact] | tuple[Fact, ...], train_paraphrases: int, held_out: bool) -> list[Example]:
    """One question per fact. With held_out, the first paraphrase not used in training."""
    examples = []
    for fact in facts:
        idx = min(train_paraphrases, len(fact.questions) - 1) if held_out else 0
        if held_out and idx < train_paraphrases:
            raise ValueError("No held-out paraphrase left: lower data.train_paraphrases")
        examples.append(Example(fact.id, fact.topic, format_prompt(fact.questions[idx]), " " + fact.answer))
    return examples


def _filter(facts: list[Fact], topics: list[str] | None) -> list[Fact]:
    return facts if topics is None else [f for f in facts if f.topic in topics]


def build_schedule(facts: list[Fact], cfg: DataConfig, seed: int) -> list[Stage]:
    rng = random.Random(seed)
    pool = list(facts)
    rng.shuffle(pool)

    probe_pool = _filter(pool, cfg.probe_topics)
    if len(probe_pool) < cfg.probe_facts:
        raise ValueError(f"Only {len(probe_pool)} facts available for {cfg.probe_facts} probe facts")
    probe = probe_pool[: cfg.probe_facts]
    probe_ids = {f.id for f in probe}

    interference_pool = [f for f in _filter(pool, cfg.interference_topics) if f.id not in probe_ids]
    needed = cfg.stages[-1]
    if len(interference_pool) < needed:
        raise ValueError(f"Only {len(interference_pool)} interference facts available, {needed} needed")

    stages = [Stage(0, tuple(probe), 0)]
    start = 0
    for i, total in enumerate(cfg.stages, start=1):
        stages.append(Stage(i, tuple(interference_pool[start:total]), total))
        start = total
    return stages


def replay_sample(seen: list[Example], fraction: float, n_new: int, rng: random.Random) -> list[Example]:
    """Old examples to mix into a stage: fraction is relative to the new examples."""
    if fraction <= 0 or not seen:
        return []
    k = min(len(seen), round(fraction * n_new))
    return rng.sample(seen, k)
