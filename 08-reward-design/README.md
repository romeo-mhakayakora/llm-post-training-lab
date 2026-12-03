# Week 8 — Reward design, evaluation and reward hacking

## Resources
- [Sharon Zhou — Intro to Post-training](https://www.deeplearning.ai/courses/fine-tuning-and-reinforcement-learning-for-llms-intro-to-post-training) — evaluation and data-driven post-training modules.
- [Yale CPSC 4880 schedule](https://nlp.cs.yale.edu/cpsc4880/schedule/)
- [Chasing the Tail: Effective Rubric-based Reward Modeling](https://arxiv.org/search/?query=Chasing+the+Tail+Effective+Rubric-based+Reward+Modeling&searchtype=all)
- [Rubrics as Rewards](https://arxiv.org/search/?query=Rubrics+as+Rewards+Reinforcement+Learning+Beyond+Verifiable+Domains&searchtype=all)

## Theory to understand
- Reward design, reward hacking and specification gaming.
- Verifiable rewards, learned rewards, LLM-as-a-judge and rubric-based rewards.
- Reward composition: correctness, format, process and task completion.
- Correlation between reward score and actual task quality.
- Generalisation, train/evaluation distribution separation and error analysis.
- Why a reward can be measured accurately while still measuring the wrong thing.

## Manual work
1. Design three reward functions for the same task.
2. List the behaviour each reward encourages and at least two loopholes per reward.
3. Construct examples where reward score and actual task quality disagree.
4. Explain the difference between a reward-model score, verifier result and human preference.
5. Propose an evaluation set that can reveal reward exploitation rather than merely confirm training performance.

## Implementation tasks
1. Reuse the Week 7 arithmetic or interactive task and define intended success criteria before writing reward code.
2. Implement separate correctness, format and task-completion reward functions.
3. Implement a combined reward with explicit weights and documented ranges.
4. Create adversarial examples that score highly while failing the real task.
5. Measure reward score against independent correctness labels and task success.
6. Build a small evaluation harness with fixed prompts, deterministic settings and repeatable scoring.
7. Add held-out task templates and report performance separately from training-template results.
8. Catalogue failure cases and propose reward changes; do not simply tune until the score rises.

## Experiments
- Vary reward weights and inspect behavioural changes.
- Compare reward ranking against independent correctness labels.
- Test generalisation on held-out question templates and environment configurations.
- Measure false positives: high reward but incorrect/unsuccessful behaviour.
- Measure false negatives: low reward despite a correct or useful result.

## Deliverable
Reward evaluation framework, reward unit tests, adversarial test cases, failure-case catalogue, metrics and report explaining how reward quality was validated.

## Compute allocation
Laptop for reward functions, evaluation harness and small model tests. Colab only for optional judge-model calls. Prefer deterministic verifiers wherever possible.
