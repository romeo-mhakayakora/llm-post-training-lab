# Week 10 — Advanced post-training research reproduction

## Resources
- [Yale CPSC 4880 schedule](https://nlp.cs.yale.edu/cpsc4880/schedule/)
- [DeepSeek-R1](https://arxiv.org/abs/2501.12948)
- [Dr. GRPO](https://arxiv.org/abs/2503.20783)
- [GSPO](https://arxiv.org/abs/2507.18071)
- [GKD](https://arxiv.org/abs/2306.13649)
- [DeepSeekMath](https://arxiv.org/abs/2402.03300)

## Theory to understand
Choose one research direction: a GRPO variant, reward modelling, on-policy distillation or reasoning-oriented RL. Do not attempt to reproduce several papers at once.
- Identify the problem the paper addresses, its assumptions and central claim.
- Separate the algorithmic contribution from model scale, data scale and engineering choices.
- Understand the baseline, objective, training data and evaluation protocol.
- Distinguish a faithful reproduction from a simplified educational implementation.

## Manual work
1. Read the selected paper and write a one-page summary of its research question and claim.
2. Reproduce the central equations in your own notation and define every term.
3. Compare the selected objective with its baseline mathematically.
4. Work through at least one small numerical example.
5. List the paper's assumptions and identify which cannot be tested with available compute.

## Implementation tasks
1. Select one paper and one specific component that can be implemented at small scale.
2. Create a reproduction plan stating what will be implemented, omitted and why.
3. Implement a simplified version of the central contribution with unit tests.
4. Create a controlled baseline using a method implemented in an earlier week.
5. Use the same prompts, data splits, reward/verifier and evaluation settings for baseline and variant.
6. Run a small experiment and record configuration, seeds, model revision, dataset revision and runtime.
7. Compare results and document discrepancies from the paper.

## Experiments
- Change one meaningful variable at a time.
- Compare against the baseline on identical prompts and reward/evaluation setup.
- Repeat selected runs where feasible to assess variance.
- Do not claim full-paper reproduction if only a simplified component was implemented.
- Record negative or inconclusive results rather than hiding them.

## Deliverable
Research reproduction notebook, implementation, baseline comparison and paper-style report clearly distinguishing reproduced components, simplifications, omitted components and limitations.

## Compute allocation
Laptop for paper analysis, derivations, unit tests and small-scale experiments. Colab for GPU-backed experiments only where required. Prefer reproducing an objective or controlled algorithmic component over imitating a large-scale training run.

## Framework comparison requirement

For the selected paper reproduction, identify whether the core method has a corresponding supported TRL workflow in the pinned release.

1. Keep the faithful/simplified research implementation separate from the framework reproduction.
2. If the method maps to SFT, reward modelling, DPO, or GRPO, run the corresponding TRL trainer on a small aligned configuration when feasible.
3. For REINFORCE/PPO or another method without a suitable supported trainer, document the support gap and compare your implementation with the closest official components; do not claim equivalence.
4. Include a table distinguishing the paper method, your implementation, TRL workflow (if any), deviations, and evidence.

**Deliverable:** research reproduction report with an explicit framework-equivalence and limitation section.
