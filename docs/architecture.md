# Architecture

## How an adapter sits in the model

LoRA does not sit behind the model. It runs in parallel to selected weight matrices inside every layer.
Layer and adapter receive the same input; their outputs are added.

```mermaid
flowchart BT
    X[input of layer i] --> W[frozen weight W<br/>base model]
    X --> L[LoRA adapter B·A<br/>trainable, small]
    W --> S((+))
    L --> S
    S --> Y[output to layer i+1]
```

With `target_modules: [q_proj, v_proj]` this happens in the query and value projections of every
attention layer. For a matrix of size 768 x 768 and rank 8, the adapter has 768 x 8 + 8 x 768 = 12,288
parameters instead of 589,824, about 2 %.

## Conditions

```mermaid
flowchart LR
    subgraph single_adapter
        Q1[every fact] --> A1[adapter main]
    end
    subgraph topic_adapters
        Q2[fact with topic] --> R[oracle router]
        R --> AF[topic_food]
        R --> AS[topic_study]
        R --> AX[... one per topic]
    end
    subgraph rag
        Q3[every fact] --> IDX[(retriever index)]
        IDX --> P[top k statements in the prompt]
    end
```

In `topic_adapters` only the adapter of the current topic is active, both while training and while
answering. The other adapters are untouched, which is exactly the property RQ2 tests.

## One run, step by step

```mermaid
sequenceDiagram
    participant Run as runner.py
    participant Data as data.py
    participant Model as model.py
    participant Train as train.py
    participant Eval as evaluate.py
    Run->>Data: build_schedule(facts, seed)
    Run->>Model: load frozen base, attach adapters
    Run->>Eval: baseline on probe facts (stage -1)
    loop every stage
        Run->>Model: activate adapter of each topic
        Run->>Train: train on the new facts (+ replay)
        Run->>Eval: probe facts, held-out paraphrase
        Run->>Run: append line to metrics.jsonl
    end
```

## Design choices

- **Fresh optimiser per stage.** A deployed assistant would start each update round from the stored
  adapter only, without optimiser state.
- **Loss on answer tokens only.** The prompt is masked with -100; the adapter learns to answer.
- **Oracle routing.** Keeps router errors out of RQ1 and RQ2. A learned router can be compared later.
- **Lazy torch imports.** Data, configs and analysis run and are tested without a GPU.
