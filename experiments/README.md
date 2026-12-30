# experiments

One YAML file per experiment. A file is the recipe: which condition, which model, which adapter
settings, which schedule, which seeds. The results of running it go to `runs/<name>/`.

Every key not set in a file falls back to the default in `src/lora_retention/config.py`. Unknown keys
raise an error. Check a file without training:

```bash
lora-retention plan experiments/e1_single_adapter_retention.yaml
```

Once an experiment has results, do not edit it; copy it to a new file with a new name instead.
