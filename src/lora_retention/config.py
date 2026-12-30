"""Experiment configuration.

Every experiment is one YAML file in ``experiments/``. It is parsed into the
dataclasses below. Unknown keys raise an error, so a typo in a YAML file
fails loudly instead of silently falling back to a default.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

CONDITIONS = ("single_adapter", "topic_adapters", "rag")


@dataclass
class ModelConfig:
    # Base model from the Hugging Face hub. Final choice is made in the pilot.
    name: str = "Qwen/Qwen2.5-0.5B"
    # GTX 1060 (Pascal) has no bf16 and very slow fp16 math, so fp32 is the default.
    dtype: str = "float32"
    device: str = "auto"  # "auto" picks cuda if available, else cpu
    max_length: int = 64


@dataclass
class LoraSettings:
    rank: int = 8
    alpha: int = 16
    dropout: float = 0.0
    target_modules: list[str] = field(default_factory=lambda: ["q_proj", "v_proj"])


@dataclass
class TrainConfig:
    learning_rate: float = 2e-4
    epochs_per_stage: int = 5
    batch_size: int = 8
    # Share of already learned examples mixed into each new stage (0 = no replay).
    replay_fraction: float = 0.0


@dataclass
class DataConfig:
    facts_file: str = "data/pilot/facts.jsonl"
    # Facts that are learned first and then probed after every stage.
    probe_facts: int = 50
    probe_topics: list[str] | None = None  # None = all topics
    # Topics the interfering facts are drawn from. None = all topics.
    interference_topics: list[str] | None = None
    # Paraphrases per fact used for training. The next paraphrase is held out for evaluation.
    train_paraphrases: int = 3
    # Cumulative number of additional (interfering) facts trained after the probe stage.
    stages: list[int] = field(default_factory=lambda: [50, 100, 200, 500])


@dataclass
class EvalConfig:
    max_new_tokens: int = 12
    # True = ask with a paraphrase never seen in training (tests recall, not string matching).
    held_out_paraphrase: bool = True
    rag_top_k: int = 3
    # "tfidf" works offline; "dense" (sentence-transformers) is the one to report.
    rag_retriever: str = "tfidf"
    rag_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class ExperimentConfig:
    name: str
    condition: str
    seeds: list[int] = field(default_factory=lambda: [0])
    description: str = ""
    model: ModelConfig = field(default_factory=ModelConfig)
    lora: LoraSettings = field(default_factory=LoraSettings)
    train: TrainConfig = field(default_factory=TrainConfig)
    data: DataConfig = field(default_factory=DataConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    output_dir: str = "runs"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_SECTIONS = {
    "model": ModelConfig,
    "lora": LoraSettings,
    "train": TrainConfig,
    "data": DataConfig,
    "eval": EvalConfig,
}


def _build(cls, values: dict[str, Any] | None, where: str):
    values = values or {}
    allowed = {f.name for f in fields(cls)}
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"Unknown keys in '{where}': {sorted(unknown)}")
    return cls(**values)


def config_from_dict(raw: dict[str, Any]) -> ExperimentConfig:
    raw = dict(raw)
    sections = {key: _build(cls, raw.pop(key, None), key) for key, cls in _SECTIONS.items()}
    cfg = _build(ExperimentConfig, raw, "top level")
    for key, value in sections.items():
        setattr(cfg, key, value)
    validate(cfg)
    return cfg


def load_config(path: str | Path) -> ExperimentConfig:
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"{path} does not contain a YAML mapping")
    return config_from_dict(raw)


def validate(cfg: ExperimentConfig) -> None:
    if cfg.condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}, got '{cfg.condition}'")
    stages = cfg.data.stages
    if any(b <= a for a, b in zip(stages, stages[1:])) or any(s <= 0 for s in stages):
        raise ValueError(f"data.stages must be positive and strictly increasing, got {stages}")
    if cfg.data.train_paraphrases < 1:
        raise ValueError("data.train_paraphrases must be at least 1")
    if not 0.0 <= cfg.train.replay_fraction <= 1.0:
        raise ValueError("train.replay_fraction must be between 0 and 1")
    if cfg.eval.rag_retriever not in ("tfidf", "dense"):
        raise ValueError("eval.rag_retriever must be 'tfidf' or 'dense'")
    if cfg.model.dtype not in ("float32", "float16", "bfloat16"):
        raise ValueError(f"model.dtype '{cfg.model.dtype}' is not supported")
