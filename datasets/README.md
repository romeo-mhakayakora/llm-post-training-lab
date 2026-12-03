# Dataset Registry and Handling

Keep downloaded datasets out of Git unless there is a clear licensing and size reason to commit a small synthetic fixture. Prefer scripts/configs that reproduce preprocessing.

## Planned sources
- Capybara — SFT.
- UltraFeedback Binarized — preference pairs / DPO.
- Anthropic HH-RLHF — reward modelling.
- Synthetic arithmetic prompts — first RLVR benchmark.
- DeepMath-103K — optional sampled mathematical reasoning set.
- Teacher-generated checked examples — distillation.

## For every dataset record
- source URL, dataset name/configuration, revision or retrieval date;
- licence and permitted use;
- original schema and selected columns;
- filters, deduplication and transformations;
- exact sample counts and split strategy;
- known quality issues and manual inspection notes.

Never commit private, restricted, or unlicensed data. Keep held-out test data separate from training and tuning.
