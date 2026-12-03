# Week 12–13 — RLVR and GRPO for language models

## Scope

This module is about using verifiable task outcomes to update a language model. The model receives a prompt, generates one or more completions, and a verifier evaluates the answer. GRPO uses groups of completions for the same prompt to construct relative learning signals.

There is **no general agent-building or interactive harness curriculum** here. The verifier is a small, controlled component used to score language-model outputs. Multi-step tool-use agents belong in a separate course.

## Resources
- [DeepSeekMath / GRPO](https://arxiv.org/abs/2402.03300)
- [DeepSeek-R1](https://arxiv.org/abs/2501.12948)
- [Dr. GRPO](https://arxiv.org/abs/2503.20783)
- [GSPO](https://arxiv.org/abs/2507.18071)
- [TRL documentation](https://huggingface.co/docs/trl/index)
- [DeepMath-103K dataset card](https://huggingface.co/datasets/trl-lib/DeepMath-103K)

Check paper versions, implementation details, dataset schema, and licences before using them. Treat newer variants as research topics, not assumed defaults.

## Part A — Reinforcement learning with verifiable rewards (RLVR)

### Theory
- Verifiable outcome rewards versus preference-model rewards.
- Exact-match, normalised numeric, symbolic, and structured-output verification.
- Answer extraction and formatting constraints.
- Sparse terminal rewards and why correct final answers do not validate every reasoning step.
- Difficulty calibration and base-policy pass rate.
- Sampling multiple completions and pass@k intuition.

### Build
1. Generate a small synthetic arithmetic dataset with independently computed answer keys.
2. Assign easy, medium, and hard difficulty labels.
3. Write a verifier with tests for correct, incorrect, equivalent-format, malformed, and adversarially formatted outputs.
4. Evaluate the untouched policy before training; inspect pass rates by difficulty.
5. Freeze train/validation/test prompt splits before tuning.
6. Generate multiple completions per prompt and store prompt, completion, model revision, sampling settings, verifier result, and termination reason.
7. Implement reward calculation and inspect the reward distribution.
8. Implement a simple language-model policy-gradient update only after the verifier and response-token masks pass tests.

## Part B — Group Relative Policy Optimisation (GRPO)

### Theory
- Multiple completions sampled for each prompt.
- Group reward mean and standard deviation.
- Relative advantage construction.
- Policy ratios and clipped objective.
- Reference-policy regularisation.
- PPO versus GRPO and the role of a learned value critic.
- Degenerate groups where all rewards are identical.
- Length bias and reward/advantage normalisation choices.

### Manual work
1. Given a prompt and several sampled completions, calculate reward mean and standard deviation.
2. Calculate group-relative advantages.
3. Work through the case where all completions receive the same reward.
4. Compare a verifier reward with a learned reward-model score.
5. Explain why groups with no reward variance provide no useful relative ranking signal.
6. Compare token-level and sequence-level objective reductions on completions of different lengths.

### Implementation tasks
1. Implement group advantage calculation and unit-test zero-variance groups.
2. Implement the simplified GRPO loss on synthetic token log probabilities.
3. Test policy ratios, clipping, reference KL, response masks, and padding.
4. Compare the implementation with the equations and a current maintained TRL implementation.
5. Run loss-level tests before any GPU experiment.
6. If compute permits, run a small LoRA-based GRPO experiment on the arithmetic task; record the actual GPU, model, sequence length, group size, and runtime.

## Research questions
- How does group size affect reward variance and compute?
- What happens when nearly every completion is correct or nearly every completion is wrong?
- How do response length and advantage normalisation affect the update?
- What bias/instability do Dr. GRPO and GSPO attempt to address?
- How do different verifier difficulty tiers affect learning signal quality?

## Experiments
- Compare group sizes on identical prompts.
- Compare reward distributions across difficulty tiers.
- Compare SFT/rejection-sampling baseline with a policy-optimised checkpoint.
- Track verifier accuracy, format validity, response length, KL, and held-out performance.
- Inspect examples where reward improves but independent correctness does not.

## Deliverables
- Synthetic RLVR dataset generator and data card.
- Independently tested answer verifier.
- Rollout record schema for prompt/completion samples.
- Tested GRPO advantage and loss functions.
- Optional small model-level run, clearly separated from loss-level testing.
- Evaluation notebook and report.

## Compute allocation
Laptop: dataset generation, verifier, tensor-level losses, unit tests, and analysis. Colab: completion generation and optional model updates. Start with small models and a small number of prompts/groups. Scale only after the verifier and update implementation are validated.

## Completion gate
You can trace a complete LLM RLVR/GRPO update from prompt to sampled completions, verified rewards, group advantages, masked token loss, and changed model parameters.

## Part B — TRL assignment: `GRPOTrainer` with your verifier

RLVR is the reward/verifier design, not a separate trainer. This assignment uses the verifier from Part A with TRL's GRPO workflow.

1. Finish the task generator, independent verifier, adversarial tests, and custom GRPO calculations first.
2. Adapt the same task dataset and verifier to the custom reward-function interface required by the installed `GRPOTrainer` release.
3. Explicitly configure policy, KL/reference behaviour, generations per prompt, sampling settings, completion length, optimiser, and reward function. Record version-specific names/defaults.
4. Run a genuine small-model GRPO update and verify model/adapter parameters changed.
5. Evaluate custom and TRL runs on the same frozen tasks. Compare pass rate, reward, KL, completion length, group reward spread, zero-variance groups, memory, and runtime.
6. Audit verifier exploitation and explain differences in advantage normalisation, loss reduction, clipping, or KL.

**Deliverable:** GRPOTrainer config/run, verifier integration, trained adapter/checkpoint, held-out metrics, and custom-versus-TRL comparison.
