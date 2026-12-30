# Guide for coding agents

Read this before changing anything. README.md explains the research; this file explains how to work in
the repository.

## Project in one paragraph

We measure how much a LoRA adapter forgets earlier learned facts when it keeps being trained on new
facts (RQ1), and whether splitting knowledge into topic-specific adapters changes that (RQ2). Facts are
fictional, so the base model cannot know them. After every training stage the probe facts are asked
with a held-out paraphrase. The output is a forgetting curve with mean and spread over seeds. RAG is a
reference condition that trains nothing.

## Invariants (do not break)

1. **The base model is frozen.** Only LoRA parameters are trained. `model.load_base_model` sets
   `requires_grad=False` on all base weights; `model.activate` enables exactly one adapter.
2. **Facts stay fictional.** Subjects and answers are generated words. Never use real-world facts.
3. **Evaluation uses a held-out paraphrase.** Training uses `data.train_paraphrases` question variants,
   evaluation asks with the next one. Do not evaluate on training prompts unless a config says
   `held_out_paraphrase: false` on purpose.
4. **Fair RAG.** RAG stores the same information the adapters train on (statement plus training
   paraphrases) and is asked with the same held-out paraphrase.
5. **Configs are the source of truth.** Every experiment is one YAML file in `experiments/`. Unknown keys
   fail. A new experiment is a new file, not an edited old one, once results exist for the old one.
6. **Runs are immutable.** `runs/` is git-ignored. A run copies its config and git commit into its folder.
   Never edit files inside an existing run folder.
7. **Torch imports stay lazy.** `config`, `facts`, `data`, `rag` (TF-IDF), `analysis` and `cli plan` must
   work without PyTorch so tests run on any laptop. Import torch, transformers and peft inside functions.
8. **Oracle routing in the core experiments.** Topic assignment is fixed and correct, so results measure
   adapter learning, not router errors. A learned router is a separate, later experiment.

## Where things live

| Path | Responsibility |
|---|---|
| `src/lora_retention/config.py` | dataclasses for YAML configs, validation |
| `src/lora_retention/facts.py` | fictional fact generator, templates per topic and relation |
| `src/lora_retention/data.py` | schedule (probe stage + interference stages), examples, replay |
| `src/lora_retention/model.py` | load frozen base model, attach and switch adapters, adapter size |
| `src/lora_retention/routing.py` | topic to adapter mapping (oracle) |
| `src/lora_retention/train.py` | one training stage, loss on answer tokens only |
| `src/lora_retention/evaluate.py` | correctness, answer log-probability, retention |
| `src/lora_retention/rag.py` | TF-IDF and dense retrievers for the RAG reference |
| `src/lora_retention/runner.py` | one experiment for one seed, writes `runs/` |
| `src/lora_retention/analysis.py` | aggregate seeds, `summary.csv` |
| `src/lora_retention/cli.py` | `generate-facts`, `plan`, `run`, `summarize` |
| `docs/measurement.md` | exact metric definitions |

## Commands

```bash
pip install -e ".[dev]"            # enough for tests and planning
pip install -e ".[train,dev]"      # plus training (install a CUDA torch build first)
pytest                             # must pass before every commit
lora-retention plan experiments/<file>.yaml
lora-retention run experiments/<file>.yaml [--seed N]
lora-retention summarize runs/<experiment>
```

Run everything from the repository root; paths in configs are relative to it.

## Hardware constraints

Training machine: GTX 1060, 6 GB, Pascal. No bf16, fp16 math is very slow. Default `dtype: float32`.
Keep the base model around 0.5B parameters, batch size small, `max_length` 64. Check memory before
raising rank or batch size.

## Conventions

- Python 3.10+, type hints, small functions, docstrings explain the why.
- Code, comments, docs and commit messages in English (the thesis is written in English).
- New metric: define it in `docs/measurement.md` first, then implement it in `evaluate.py`, then test it.
- New experiment: copy the closest YAML, change the `name` to the new file name, run `lora-retention plan`.
- Tests that need torch use `pytest.importorskip` so the suite still passes without it.
- Do not commit model weights, adapters or run outputs. Commit a `summary.csv` only on purpose.

## Current status and next steps

1. The training PC is being set up. Until then nothing has been trained; the torch code path is only
   checked by `tests/test_smoke_training.py`, which needs torch, transformers and peft installed.
2. Next: run `pilot_single_adapter`, check that stage 0 accuracy is high (the adapter learned the probe
   facts) and that the baseline (stage -1) is near zero. Then tune `learning_rate` and
   `epochs_per_stage` so stage 0 reaches high accuracy, and fix the base model.
3. Then E1 to E4 with three seeds each.

## Decision log

| Date | Decision | Reason |
|---|---|---|
| 2026-12-23 | Research questions as proposed by the reviewing professor | sharper, measurable scope |
| 2026-12-30 | Oracle routing in core experiments | isolates adapter learning from routing errors |
| 2026-12-30 | Matched-capacity control (rank 48 vs 6 x rank 8) | separates effect of splitting from parameter count |
| 2026-12-30 | Dense retrieval for the reported RAG numbers | TF-IDF misses paraphrases and would underrate RAG |
| 2026-12-30 | fp32 default | GTX 1060 has no bf16 and slow fp16 |
