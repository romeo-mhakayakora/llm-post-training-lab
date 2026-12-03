# Experiments

Store one directory per experiment. Keep data/config/code/results identifiable and avoid committing large checkpoints.

Suggested layout:

```
experiments/
  2026-12-xx-sft-capybara-small/
    config.yaml
    README.md
    metrics.json
    environment.txt
    notes.md
```

Every run must record model/revision, dataset/revision and split counts, tokenizer/template, seed, software versions, hardware, training parameters, evaluation set, metrics, checkpoint location, and known limitations.

Use smoke tests and tiny overfit tests before full runs.
