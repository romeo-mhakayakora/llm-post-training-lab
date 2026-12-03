# Week 12 — Final engineering project: Lightweight LLM Post-Training Laboratory

## Resources
- [GitHub](https://github.com/)
- [PyTorch](https://pytorch.org/docs/stable/index.html)
- [Transformers](https://huggingface.co/docs/transformers/index)
- [Datasets](https://huggingface.co/docs/datasets/index)
- [TRL](https://huggingface.co/docs/trl/index)
- [PEFT](https://huggingface.co/docs/peft/index)

## Theory to understand
- Review the end-to-end post-training lifecycle and identify which methods are sequential stages versus alternative optimisation routes.
- Review assumptions behind SFT, reward modelling, PPO, DPO, GRPO/RLVR and distillation.
- Review evaluation validity, dataset limitations, compute constraints, reproducibility and responsible reporting.
- Understand why a working training script is not sufficient evidence that a method improved a model.

## Manual work
1. Write a concise explanation of each implemented objective, its inputs and assumptions.
2. Draw the full data/training/evaluation architecture.
3. Document what experiments can and cannot establish.
4. Identify the most important limitations and propose the next experiment that would reduce uncertainty.

## Implementation tasks
1. Organise code into implementations, notebooks, configurations, data preparation, evaluation and reports.
2. Provide setup instructions for local development and Colab; document hardware assumptions.
3. Include data manifests, licences, split seeds and model/dataset revisions. Do not commit private data or large checkpoints without a clear reason.
4. Include SFT, manual LoRA, reward modelling, REINFORCE, PPO, DPO, GRPO/RLVR and distillation components.
5. Include the Week 7 harness/environment pipeline: environment contract, trajectory schema, reward/verifier and policy-training loop.
6. Include unit tests for losses, masks, reward functions, trajectory validation and checkpoint reloads.
7. Provide fixed evaluation prompts/tasks and scripts that reproduce reported metrics.
8. Include at least one 1.5B LoRA/QLoRA scaling experiment if Colab resources permit; otherwise document the hardware limit and smaller substitute.
9. Re-run a representative experiment from a clean runtime and verify saved adapters/checkpoints can be loaded.

## Experiments
- Build an experiment matrix listing method, model, dataset, configuration, compute, metric and result.
- Re-run a representative experiment with a clean environment.
- Verify evaluation scripts reproduce reported metrics.
- Compare at least one pair of methods under a consistent evaluation setup.
- Record negative results, instability, reward exploits and limitations.

## Deliverable
Public-ready GitHub repository, technical report, experiment matrix, reproducible notebooks/configurations, selected checkpoints/adapters where appropriate and a clear limitations section.

## Compute allocation
Laptop for repository engineering, reports, tests and small experiments. Colab for selected GPU-backed training runs. The project must remain reproducible without requiring a large model or continuous GPU access.

## Required framework component of the final project

The final project must include both a from-scratch implementation and a TRL implementation for at least one method with a suitable maintained trainer (prefer SFT, DPO, or GRPO based on the project objective).

1. Select one method and justify why its TRL trainer is a valid match for the custom objective.
2. Run both implementations from aligned starting checkpoints and data splits.
3. Compare held-out behaviour, objective details, trainable parameters, runtime, memory, and failure modes.
4. Include exact package versions and complete configs.
5. If the project method is REINFORCE or PPO and no suitable trainer exists in the pinned release, keep the custom implementation and include a documented TRL support investigation instead of a fake framework reproduction.

**Final deliverable:** paired implementation, reproducible comparison, raw evaluation outputs, and a report that clearly separates measured results from assumptions.
