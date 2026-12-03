# Week 7 — GRPO and reinforcement learning with verifiable rewards (RLVR)

This week has two connected parts. Part A introduces GRPO on tasks with objectively checkable answers. Part B extends the same rollout-and-update idea to a small interactive environment. The focus is **training a model through a harness**, not learning how to build general-purpose agents; agent construction belongs in the separate AI Agents course.

## Resources
- [Stanford CS336](https://cs336.stanford.edu/) — selected mid/post-training and RLVR lectures; check the current page for lecture numbering and Assignment 5.
- [DeepSeek-R1](https://arxiv.org/abs/2501.12948)
- [DeepSeekMath / GRPO](https://arxiv.org/abs/2402.03300)
- [Dr. GRPO](https://arxiv.org/abs/2503.20783)
- [GSPO](https://arxiv.org/abs/2507.18071)
- [DeepMath-103K](https://huggingface.co/datasets/trl-lib/DeepMath-103K)

## Theory to understand
- Group-based policy optimisation and group-relative advantages.
- Reward normalisation, policy ratios and clipping/objective components.
- Verifiable rewards versus preference-based rewards.
- PPO versus GRPO: critic/value-model requirements, group sampling and advantage construction.
- Why a group with identical rewards can produce zero or undefined normalised advantages and how implementations should handle it.
- Harness architecture: policy/model, observation, action, execution layer, environment, tool result, trajectory recorder, reward/verifier and trainer.
- Demonstrations versus policy-generated rollouts; offline behavioural cloning versus on-policy interaction.
- Outcome rewards versus step/process rewards, and how environment feedback becomes training data.

## Manual work
1. Given several completions for one prompt, calculate rewards, group mean and standard deviation.
2. Calculate normalised group-relative advantages and a simplified GRPO update.
3. Explain what happens when every completion receives the same reward.
4. Compare a verifier reward (exact arithmetic answer) with a preference-model reward.
5. Draw the harness-to-trainer data flow and label observations, actions, tool results and rewards.
6. Given an interaction trace, identify state/action/reward sequence and determine which actions/tokens receive credit.

## Implementation tasks — Part A: single-turn RLVR
1. Create a synthetic arithmetic dataset with deterministic answers and difficulty labels; start with about 500 prompts.
2. Use a small instruction model such as Qwen2.5-0.5B-Instruct and generate several responses per prompt.
3. Implement robust answer extraction and exact-match reward. Unit-test correct, incorrect, malformed and adversarially formatted answers.
4. Implement group advantage calculation and a simplified GRPO loss.
5. Test the objective on synthetic tensors before any model training.
6. Attempt a small LoRA-based GRPO experiment on Colab; optionally evaluate a selected DeepMath subset after checking schema and quality.

## Implementation tasks — Part B: interactive harness training
7. Build a tiny deterministic environment, such as a multi-step arithmetic tool task or constrained grid/navigation task. Document observations, legal actions, transition function, terminal condition and verifier.
8. Implement a harness loop: receive observation → ask policy for action → validate and execute action → return environment result → record transition. Do not execute arbitrary generated shell commands or code on the host; keep actions inside the toy environment.
9. Define a trajectory schema with episode ID, step index, observation, action, arguments, tool result, reward, terminal flag and policy log-probability where available.
10. Collect expert demonstrations and train a small policy with supervised behavioural cloning.
11. Collect rollouts from the current policy. Add deterministic outcome rewards first; add process rewards only when their meaning is clearly defined.
12. Convert trajectories into training examples and implement a policy-gradient update. Start with REINFORCE; then compare PPO or a group-relative update when multiple sampled trajectories are available.
13. Evaluate task success, legal-action rate, steps to completion and recovery from invalid actions.

## Experiments
- Compare group sizes, reward functions and difficulty levels in arithmetic RLVR.
- Track exact-match accuracy, format validity and reward distribution.
- Compare demonstration-only SFT with policy-generated rollout training.
- Compare sparse terminal reward with a carefully designed step reward; inspect whether shaping creates shortcuts.
- Test held-out environment configurations and altered task wording.
- Inspect whether the model learns formatting/tool-call syntax without improving actual task success.

## Deliverable
GRPO implementation, arithmetic data/environment generator, harness and trajectory recorder, behavioural-cloning baseline, one policy-optimisation experiment, evaluation notebook and report explaining reward design, limitations and what was genuinely trained.

## Compute allocation
Laptop: synthetic data, toy environment, harness, trajectory storage, reward functions and loss unit tests. Colab: model generation and optional policy training. Start with a small model; 1.5B is optional. Keep the environment deterministic and cheap before attempting larger interactive benchmarks.
