"""Running one experiment for one seed.

Flow for the adapter conditions:

1. Load facts, build the schedule (probe stage + interference stages).
2. Load the frozen base model and attach the adapter(s).
3. Evaluate once before any training (baseline, stage -1).
4. For every stage: route the new facts to their adapter, train, then
   evaluate the probe facts and log the result.

The RAG condition skips training. It adds the statements of each stage to the
retriever and evaluates the probe facts with retrieved context.

Everything a run produces goes to ``runs/<experiment>/<timestamp>_seed<k>/``.
"""

from __future__ import annotations

import json
import platform
import random
import subprocess
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import yaml

from .config import ExperimentConfig
from .data import Example, Stage, build_schedule, eval_examples, replay_sample, training_examples
from .evaluate import evaluate_examples, retention, summarize_records
from .facts import load_facts
from .rag import build_rag_prompt, index_text, make_retriever
from .routing import OracleRouter


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def make_run_dir(cfg: ExperimentConfig, seed: int) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path(cfg.output_dir) / cfg.name / f"{stamp}_seed{seed}"
    (run_dir / "predictions").mkdir(parents=True, exist_ok=True)
    return run_dir


def _write_meta(run_dir: Path, cfg: ExperimentConfig, seed: int, device) -> None:
    import peft
    import torch
    import transformers

    meta = {
        "experiment": cfg.name,
        "condition": cfg.condition,
        "seed": seed,
        "git_commit": _git_commit(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "started": datetime.now().isoformat(timespec="seconds"),
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg.to_dict(), fh, sort_keys=False)


class MetricsLogger:
    def __init__(self, run_dir: Path, cfg: ExperimentConfig, seed: int) -> None:
        self.run_dir = run_dir
        self.cfg = cfg
        self.seed = seed
        self.initial_accuracy: float | None = None

    def log(self, stage_index: int, cumulative: int | None, n_new: int, records: list[dict],
            storage_bytes: int, n_adapters: int, train_stats: dict | None, seconds: float) -> dict:
        summary = summarize_records(records)
        if stage_index == 0:
            self.initial_accuracy = summary["accuracy"]
        row = {
            "experiment": self.cfg.name,
            "condition": self.cfg.condition,
            "seed": self.seed,
            "stage": stage_index,
            "cumulative_interference": cumulative,
            "new_facts": n_new,
            "accuracy": summary["accuracy"],
            "mean_answer_logprob": summary["mean_answer_logprob"],
            "retention": None if self.initial_accuracy is None or stage_index < 0
            else retention(summary["accuracy"], self.initial_accuracy),
            "storage_bytes": storage_bytes,
            "n_adapters": n_adapters,
            "train": train_stats,
            "seconds": round(seconds, 1),
        }
        with open(self.run_dir / "metrics.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        with open(self.run_dir / "predictions" / f"stage_{stage_index:02d}.jsonl", "w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[{self.cfg.name} seed={self.seed}] stage {stage_index:>2} "
              f"interference={cumulative} acc={summary['accuracy']:.3f} "
              f"logp={summary['mean_answer_logprob']:.3f} retention={row['retention']}")
        return row


def _seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    torch.manual_seed(seed)


def run_experiment(cfg: ExperimentConfig, seed: int) -> Path:
    from .model import activate, adapter_bytes, attach_adapters, load_base_model
    from .train import train_stage

    _seed_everything(seed)
    facts = load_facts(cfg.data.facts_file)
    stages = build_schedule(facts, cfg.data, seed)
    probe_eval = eval_examples(stages[0].facts, cfg.data.train_paraphrases, cfg.eval.held_out_paraphrase)

    model, tokenizer, device = load_base_model(cfg.model)
    run_dir = make_run_dir(cfg, seed)
    _write_meta(run_dir, cfg, seed, device)
    logger = MetricsLogger(run_dir, cfg, seed)
    ev = dict(max_new_tokens=cfg.eval.max_new_tokens, device=device)

    if cfg.condition == "rag":
        _run_rag(cfg, stages, probe_eval, model, tokenizer, logger, ev)
        return run_dir

    router = OracleRouter()
    if cfg.condition == "single_adapter":
        names = ["main"]
        route = lambda topic: "main"  # noqa: E731
    else:
        topics = sorted({f.topic for s in stages for f in s.facts})
        names = [router.route(t) for t in topics]
        route = router.route

    peft_model = attach_adapters(model, cfg.lora, names)
    rng = random.Random(seed)
    seen: dict[str, list[Example]] = defaultdict(list)

    def evaluate_probe() -> list[dict]:
        by_adapter: dict[str, list[Example]] = defaultdict(list)
        for ex in probe_eval:
            by_adapter[route(ex.topic)].append(ex)
        records = []
        for name, items in by_adapter.items():
            activate(peft_model, name)
            records.extend(evaluate_examples(peft_model, tokenizer, items, **ev))
        return records

    def storage() -> int:
        return sum(adapter_bytes(peft_model, n) for n in names)

    t0 = time.time()
    logger.log(-1, None, 0, evaluate_probe(), storage(), len(names), None, time.time() - t0)

    for stage in stages:
        t0 = time.time()
        new_by_adapter: dict[str, list[Example]] = defaultdict(list)
        for ex in training_examples(stage.facts, cfg.data.train_paraphrases):
            new_by_adapter[route(ex.topic)].append(ex)
        stats = {}
        for name, new in new_by_adapter.items():
            params = activate(peft_model, name)
            replay = replay_sample(seen[name], cfg.train.replay_fraction, len(new), rng)
            stats[name] = train_stage(peft_model, tokenizer, params, new + replay, cfg.train,
                                      cfg.model.max_length, device, seed * 1000 + stage.index)
            seen[name].extend(new)
        logger.log(stage.index, stage.cumulative_interference, len(stage.facts), evaluate_probe(),
                   storage(), len(names), stats, time.time() - t0)
    return run_dir


def _run_rag(cfg: ExperimentConfig, stages: list[Stage], probe_eval: list[Example], model, tokenizer,
             logger: MetricsLogger, ev: dict) -> None:
    retriever = make_retriever(cfg.eval.rag_retriever, cfg.eval.rag_embedding_model, str(ev["device"]))
    k = cfg.data.train_paraphrases
    t0 = time.time()
    logger.log(-1, None, 0, evaluate_examples(model, tokenizer, probe_eval, **ev), 0, 0, None, time.time() - t0)
    for stage in stages:
        t0 = time.time()
        # Same information the adapters train on: statement plus training paraphrases.
        retriever.add([index_text(f.statement, f.questions[:k]) for f in stage.facts],
                      [f.statement for f in stage.facts])
        overrides = {
            ex.fact_id: build_rag_prompt(ex.prompt, retriever.retrieve(ex.prompt, cfg.eval.rag_top_k))
            for ex in probe_eval
        }
        records = evaluate_examples(model, tokenizer, probe_eval, prompt_override=overrides, **ev)
        logger.log(stage.index, stage.cumulative_interference, len(stage.facts), records,
                   retriever.storage_bytes(), 0, None, time.time() - t0)
