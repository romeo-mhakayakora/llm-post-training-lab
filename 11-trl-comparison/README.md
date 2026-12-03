# Week 11 — Compare manual implementations with Hugging Face TRL

## Resources
- [Hugging Face TRL documentation](https://huggingface.co/docs/trl/index)
- [TRL quickstart](https://huggingface.co/docs/trl/quickstart)
- [TRL dataset formats](https://huggingface.co/docs/trl/dataset_formats)
- [Hugging Face PEFT documentation](https://huggingface.co/docs/peft/index)

## Theory to understand
- Read trainer documentation for the methods actually implemented in this programme.
- Understand trainer inputs, dataset formats, collators, reference-model handling and objective definitions.
- Understand gradient accumulation, checkpointing, optimiser settings, logging and evaluation.
- Identify defaults that can change results: truncation, generation settings, loss reduction, masking, beta, clipping and reference policy.
- Understand why a library trainer is an implementation convenience, not a substitute for understanding the algorithm.

## Manual work
1. Trace a batch through a trainer: formatting, tokenisation, masks, forward pass, loss, backward pass and optimiser update.
2. Compare the trainer's objective definition with your own implementation.
3. For a tiny controlled batch, calculate expected loss manually and identify what should match.
4. Record installed TRL, Transformers, PEFT and PyTorch versions.

## Implementation tasks
1. Pin a compatible package set and record Python/CUDA/runtime details.
2. Re-run a minimal SFT experiment using SFTTrainer.
3. Compare reward-model training with RewardTrainer where supported by the pinned version.
4. Re-run DPO using DPOTrainer with the same policy, reference model, dataset split and beta as the manual experiment.
5. Re-run GRPO using GRPOTrainer where supported by the pinned version and task format.
6. Use PPO trainer functionality only if supported by the pinned version; document version-specific changes rather than assuming APIs are stable.
7. Inspect trainer configuration and relevant source code for masking, loss computation, generation and checkpoint behaviour.
8. Compare saved outputs and evaluation metrics with manual implementations.

## Experiments
- Compare loss values on a controlled tiny batch where possible.
- Compare training stability and results without assuming differences are bugs.
- Identify differences in defaults, data formatting, reduction conventions and implementation details.
- Measure setup complexity, runtime, memory and reproducibility.

## Deliverable
Manual-versus-TRL comparison report, pinned environment file, reproducible notebooks/configurations and a table describing objective differences, defaults, metrics and limitations.

## Compute allocation
Laptop for source inspection, version checks and tiny tests. Colab for model training. Keep comparison small and use identical evaluation prompts and data splits.

## Required practical assignments — compare by method

Use the custom implementations and runs produced in the relevant method modules. This module consolidates comparisons; it does not replace the week-specific TRL assignments.

1. Run/verify the TRL SFT, PEFT-LoRA, RewardTrainer, DPOTrainer, and GRPOTrainer workflows from their respective modules.
2. Preserve exact package versions, trainer configs, dataset splits, model revisions, and evaluation settings.
3. For REINFORCE and PPO, report actual support in the pinned TRL release. Keep custom training as the reference where no suitable maintained trainer exists.
4. Build a comparison matrix covering objective, data format, masking, trainable parameters, reference model/KL, loss reduction, metrics, runtime, peak memory, and behavioural results.
5. Explain which abstractions improve productivity and which defaults/transformations could alter the experiment.
6. Re-run one controlled-batch objective comparison and one held-out generation comparison.

**Deliverable:** completed comparison matrix, reproducible configs, metrics, and technical report with honest non-equivalence notes.
