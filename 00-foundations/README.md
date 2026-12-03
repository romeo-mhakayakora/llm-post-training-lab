# Foundations and Setup

Use this folder before Week 01 and revisit it whenever a later experiment breaks.

## Objectives
- Understand the causal language-model training pipeline.
- Build a reproducible Python/PyTorch environment.
- Inspect datasets, tokenizers, chat templates, model configs, and hardware.
- Establish fixed train/validation/test splits and experiment metadata.

## Tasks
1. Record Python, PyTorch, CUDA, Transformers, Datasets, PEFT, and TRL versions.
2. In Colab, print GPU name and available VRAM; do not assume a particular accelerator.
3. Inspect a model config and tokenizer; print special tokens and chat template.
4. Load a tiny dataset sample and inspect columns, nulls, lengths, duplicates, and examples.
5. Write a split validator that rejects overlapping IDs or duplicate normalized examples across splits.
6. Create a tiny batch and print input_ids, attention_mask, labels, decoded input, and decoded target.
7. Calculate one cross-entropy example by hand and verify it in PyTorch.

## Required outputs
- environment.md
- dataset_card.md
- tensor_walkthrough.md
- split_validation.py
- tests/
- one smoke-test notebook

See the Week 00 section in [ROADMAP.md](../ROADMAP.md).
