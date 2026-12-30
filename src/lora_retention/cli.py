"""Command line entry point.

    lora-retention generate-facts --out data/pilot/facts.jsonl
    lora-retention plan experiments/pilot_single_adapter.yaml   # no GPU needed
    lora-retention run experiments/pilot_single_adapter.yaml [--seed 0]
    lora-retention summarize runs/pilot_single_adapter
"""

from __future__ import annotations

import argparse
from collections import Counter

from .analysis import aggregate, format_table, load_rows, write_summary
from .config import load_config
from .data import build_schedule, training_examples
from .facts import generate_facts, load_facts, save_facts


def _generate(args) -> None:
    facts = generate_facts(n_persons=args.persons, seed=args.seed)
    save_facts(facts, args.out)
    print(f"Wrote {len(facts)} facts to {args.out}")


def _plan(args) -> None:
    cfg = load_config(args.config)
    facts = load_facts(cfg.data.facts_file)
    seed = cfg.seeds[0]
    stages = build_schedule(facts, cfg.data, seed)
    print(f"{cfg.name} ({cfg.condition}), seeds {cfg.seeds}")
    for stage in stages:
        topics = Counter(f.topic for f in stage.facts)
        n_ex = len(training_examples(stage.facts, cfg.data.train_paraphrases))
        print(f"  stage {stage.index:>2}: {len(stage.facts):>4} facts, {n_ex:>5} training examples, "
              f"cumulative interference {stage.cumulative_interference:>4}, topics {dict(topics)}")


def _run(args) -> None:
    from .runner import run_experiment

    cfg = load_config(args.config)
    seeds = [args.seed] if args.seed is not None else cfg.seeds
    for seed in seeds:
        run_dir = run_experiment(cfg, seed)
        print(f"Finished seed {seed}: {run_dir}")


def _summarize(args) -> None:
    print(format_table(aggregate(load_rows(args.experiment_dir))))
    print(f"\nWrote {write_summary(args.experiment_dir)}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="lora-retention")
    sub = parser.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate-facts", help="create the synthetic fact set")
    g.add_argument("--out", default="data/pilot/facts.jsonl")
    g.add_argument("--persons", type=int, default=200)
    g.add_argument("--seed", type=int, default=0)
    g.set_defaults(func=_generate)

    p = sub.add_parser("plan", help="show the training schedule of an experiment without training")
    p.add_argument("config")
    p.set_defaults(func=_plan)

    r = sub.add_parser("run", help="run an experiment (needs torch, transformers, peft)")
    r.add_argument("config")
    r.add_argument("--seed", type=int, default=None, help="run only this seed")
    r.set_defaults(func=_run)

    s = sub.add_parser("summarize", help="aggregate all runs of one experiment")
    s.add_argument("experiment_dir")
    s.set_defaults(func=_summarize)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
