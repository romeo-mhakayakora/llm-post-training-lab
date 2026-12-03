# Week 07 — GRPO, RLVR, and Interactive Harness Training

This folder covers model training through interactions, not general agent construction. See the Week 07 section in [ROADMAP.md](../ROADMAP.md).

## Part A — Single-turn verifiable tasks
- [ ] Create synthetic arithmetic prompts with independently checked answers.
- [ ] Implement a deterministic verifier.
- [ ] Sample multiple completions per prompt.
- [ ] Calculate group-relative advantages and handle equal-reward groups.
- [ ] Implement and test the GRPO objective on tiny tensors.
- [ ] Compare group sizes and reward formulations.

## Part B — Multi-step environment interaction
- [ ] Implement a small deterministic text environment.
- [ ] Define reset/step/termination and a narrow action schema.
- [ ] Build a minimal harness that passes observations to the policy and executes actions.
- [ ] Log full trajectories with episode IDs, observations, actions, tool outputs, rewards, and terminal flags.
- [ ] Create an independent task verifier.
- [ ] Collect scripted demonstrations and train with SFT/behavioural cloning.
- [ ] Collect policy-generated rollouts and implement a small policy-gradient update.
- [ ] Compare demonstration learning and interactive policy optimisation.
- [ ] Evaluate on held-out environment variants.

## Safety and integrity
Never execute arbitrary model-generated shell/code against the host. Use a constrained, resettable toy environment. The verifier must inspect actual environment state, not the model's textual claim of success.
