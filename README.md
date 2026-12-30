# Retention and Interference in Continually Trained LoRA Adapters

Student research project (Studienarbeit), DHBW Mannheim, Integrated Engineering / Project Engineering.
Author: Finn Traud. Supervisor: Dr. Jörn Sommer.

A personal AI assistant could remember its user by training small LoRA adapters on what it learns in
conversations, instead of searching a growing database (RAG) on every request. The catch is forgetting:
every new training round can overwrite what the adapter learned before. This project measures that
forgetting and tests whether splitting knowledge into topic-specific adapters reduces it.

## Research questions

1. **RQ1** To what extent does training a LoRA adapter on new information affect the retention of
   information it has already learned?
2. **RQ2** What is the effect of partitioning knowledge into topic-specific adapters?

The measurable result is a forgetting curve: the share of earlier learned facts that the model still
recalls after N additional trained facts, with mean and spread over several seeds.

## Architecture

```mermaid
flowchart LR
    F[facts.py<br/>fictional facts<br/>4 paraphrases each] --> D[data.py<br/>schedule: probe stage<br/>+ interference stages]
    C[experiments/*.yaml] --> R
    D --> R[runner.py<br/>one run per seed]
    R --> M[model.py<br/>frozen base model<br/>+ LoRA adapter bank]
    R --> RT[routing.py<br/>oracle topic router]
    RT --> M
    R --> T[train.py<br/>train active adapter<br/>loss on answer tokens]
    T --> M
    R --> E[evaluate.py<br/>accuracy + answer log-prob<br/>on held-out paraphrase]
    E --> M
    R --> G[rag.py<br/>RAG reference<br/>no training]
    R --> O[(runs/&lt;experiment&gt;/&lt;run&gt;<br/>metrics.jsonl<br/>predictions)]
    O --> A[analysis.py<br/>mean and std over seeds]
```

One run follows the same steps for every condition.

1. **Facts.** `facts.py` creates 3,600 fictional facts (200 made-up persons x 18 relations, 6 topics).
   Names and answers are invented words, so the base model cannot know any fact in advance.
2. **Schedule.** `data.py` picks 50 probe facts for stage 0 and splits further facts into interference
   stages. `stages: [50, 100, 200, 500]` means 50, 100, 200 and 500 additional facts in total after stage 0.
3. **Model.** `model.py` loads the base model, freezes all its weights and attaches the adapters.
   `single_adapter` uses one adapter, `topic_adapters` one adapter per topic.
4. **Routing.** `routing.py` sends each fact to the adapter of its topic. The assignment is fixed
   (oracle) so that only the learning behaviour of the adapters is measured.
5. **Training.** `train.py` trains only the active adapter on the new facts of a stage, optionally with a
   share of old facts mixed in (replay).
6. **Evaluation.** After every stage `evaluate.py` asks all probe facts with a paraphrase that was never
   used in training and records correctness and the log-probability of the correct answer.
7. **RAG reference.** The `rag` condition trains nothing. It stores the same information in a retriever and
   puts the top matches into the prompt.
8. **Logging and analysis.** Every stage writes one line to `runs/.../metrics.jsonl`. `analysis.py`
   aggregates all seeds of one experiment.

More detail in [docs/architecture.md](docs/architecture.md) and [docs/measurement.md](docs/measurement.md).

## Repository layout

```
.
├── AGENTS.md            guide for coding agents (CLAUDE.md points here)
├── README.md
├── data/                fictional fact set (generated, see data/README.md)
├── docs/                architecture and measurement definitions
├── experiments/         one YAML file per experiment: what to run
├── notebooks/           analysis and plots, read from runs/
├── runs/                output of every run: what came out (not in git)
├── src/lora_retention/  all code
└── tests/               pytest suite, runs without a GPU
```

`experiments/` holds the recipes, `runs/` holds the results. A run never changes its recipe: the exact
configuration is copied into the run folder.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
# Install PyTorch first with the CUDA build that matches your driver (see pytorch.org), then:
pip install -e ".[train,dev]"

lora-retention generate-facts --out data/pilot/facts.jsonl   # already committed, regenerates identically
lora-retention plan experiments/pilot_single_adapter.yaml     # shows the schedule, no GPU needed
lora-retention run  experiments/pilot_single_adapter.yaml     # trains and evaluates
lora-retention summarize runs/pilot_single_adapter            # table + summary.csv
pytest                                                        # tests, no GPU needed
```

Run all commands from the repository root.

## Experiments

| File | Condition | Question | Purpose |
|---|---|---|---|
| `pilot_single_adapter` | one adapter, rank 8 | setup | check the pipeline, first forgetting curve |
| `e1_single_adapter_retention` | one adapter, rank 8 | RQ1 | forgetting curve up to 1,000 interfering facts |
| `e2_topic_adapters` | six topic adapters, rank 8 | RQ2 | same schedule, knowledge split by topic |
| `e2_single_adapter_matched_capacity` | one adapter, rank 48 | RQ2 control | same parameter count as six rank-8 adapters |
| `e3_similarity_same_topic` | one adapter | RQ1/RQ2 | interference from the same topic |
| `e3_similarity_other_topics` | one adapter | RQ1/RQ2 | interference from other topics |
| `e4_rag_reference` | RAG, dense retrieval | reference | accuracy and storage without training |

The matched-capacity control matters: if topic adapters forget less, it must be because of the split and
not simply because six adapters have more parameters than one.

## Hardware

Training runs on a GTX 1060 with 6 GB. That GPU has no bf16 support and very slow fp16 arithmetic, so
the default is `dtype: float32` with a base model of about 0.5B parameters. The base model is configurable
per experiment and is finalised after the pilot.

## Status

- [x] Repository structure, fact generator, schedule, configs, tests
- [x] Training, evaluation, RAG reference and analysis code
- [ ] Set up the training PC, install CUDA, PyTorch
- [ ] Run the pilot, choose base model and learning rate
- [ ] Run E1 to E4 with three seeds each
- [ ] Analysis notebooks and plots
- [ ] Write the thesis (English)
