# runs

Output of every experiment run. Created by `lora-retention run` and ignored by git.

```
runs/<experiment>/<YYYYMMDD-HHMMSS>_seed<k>/
├── config.yaml        exact configuration of this run
├── meta.json          git commit, library versions, GPU
├── metrics.jsonl      one line per stage (accuracy, retention, log-prob, storage)
└── predictions/       one file per stage with every probe answer
runs/<experiment>/summary.csv   written by `lora-retention summarize`
```

To keep a result in the repository, add the summary on purpose, for example
`git add -f runs/e1_single_adapter_retention/summary.csv`.
