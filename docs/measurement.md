# Measurement

This file defines every number the experiments report. Code in `src/lora_retention/evaluate.py` and
`src/lora_retention/runner.py` implements exactly these definitions.

## What "not forgetting" means here

A fact counts as retained if the model still recalls it after further training. Recall is tested with a
question paraphrase that was never used in training, so the model has to know the fact, not repeat a
trained string. Perfect recall of everything is not the goal; the goal is to measure how recall decays.

## Stages

| Stage | What happens |
|---|---|
| -1 | baseline before any training (expected near 0, the facts are fictional) |
| 0 | the adapter learns the 50 probe facts |
| 1..n | the adapter learns additional facts; the probe facts are not trained again |

`cumulative_interference` is the number of additional facts trained after stage 0, so far.

## Metrics per stage

**Accuracy.** Share of probe facts whose generated answer contains the correct answer as whole words in
the first line (greedy decoding, case and punctuation ignored).

**Retention.** Accuracy at a stage divided by accuracy at stage 0. It answers "what share of what was
learned is still there".

**Answer log-probability.** Mean log-probability per token that the model assigns to the correct answer
given the question. It is continuous, so it shows knowledge fading before the generated answer flips
from right to wrong. Closer to 0 is better.

**Storage.** Bytes needed to keep the learned knowledge. For adapters: number of LoRA parameters times
bytes per parameter. For RAG: stored text plus index.

## Worked example

Fifty probe facts, one seed.

| Stage | Interference | Correct | Accuracy | Retention |
|---|---|---|---|---|
| 0 | 0 | 45 of 50 | 0.90 | 1.00 |
| 1 | 50 | 42 of 50 | 0.84 | 0.84 / 0.90 = 0.93 |
| 2 | 100 | 36 of 50 | 0.72 | 0.72 / 0.90 = 0.80 |
| 3 | 200 | 27 of 50 | 0.54 | 0.54 / 0.90 = 0.60 |

The numbers are invented to show the arithmetic.

## Across seeds

Each experiment runs with three seeds. A seed changes which facts are probe facts, the order of the
interference facts and the adapter initialisation. `lora-retention summarize` reports mean and sample
standard deviation per stage.

## Derived results for the thesis

- **Forgetting curve.** Retention over cumulative interference, per condition.
- **Half-life.** Cumulative interference at which retention first drops below 0.5 (interpolated).
- **RQ2 effect.** Difference in retention between topic adapters and the matched-capacity single adapter
  at the same stage.
