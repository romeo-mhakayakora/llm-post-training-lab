# Week 11 — Reward design and reward-model evaluation

## Why this comes before RLVR and GRPO

A policy-optimisation algorithm can optimise the signal it is given, including a flawed signal. Reward design and evaluation therefore come **before** the RLVR/GRPO training modules. This week asks whether the reward/verifier measures the behaviour the experiment actually intends to improve.

## Resources
- [InstructGPT](https://arxiv.org/abs/2203.02155)
- [Learning to Summarize from Human Feedback](https://arxiv.org/abs/2009.01325)
- [TRL documentation](https://huggingface.co/docs/trl/index)
- [RewardBench](https://arxiv.org/abs/2403.13787)

## Theory to understand
- Verifiable rewards, learned reward models, rubric-based rewards, and LLM-as-a-judge.
- Reward hacking and specification gaming.
- Reward composition, scaling, and conflicting objectives.
- Correlation between reward scores and independent task quality.
- Judge reliability, position bias, verbosity bias, prompt sensitivity, and calibration.
- False positives: high reward despite incorrect or unhelpful output.
- False negatives: low reward despite correct or useful output.
- Reward over-optimisation and distribution shift.
- Why a verifier can be deterministic and still encode the wrong specification.

## Manual work
1. Write a reward specification for one narrow language-model task before writing code.
2. Design at least three reward formulations for that task.
3. List behaviours each formulation encourages and at least two loopholes per formulation.
4. Construct examples where reward score and actual quality disagree.
5. Explain the difference between reward-model score, verifier result, and human preference.
6. Define an independent evaluation procedure that is not identical to the training reward.

## Implementation tasks
1. Implement separate correctness, format, and task-specific reward components.
2. Add unit tests for edge cases and adversarially formatted completions.
3. Build a small adversarial set designed to exploit the reward.
4. Compare reward scores with independently computed labels or carefully reviewed human judgements.
5. Measure false-positive and false-negative rates.
6. Evaluate on held-out prompt templates and paraphrases.
7. For judge-model rewards, test answer order, repeated judgements, and rubric sensitivity; do not treat a judge score as ground truth.
8. Freeze the reward and evaluation protocol before the RLVR/GRPO experiment.

## Experiments
- Vary reward weights and inspect behaviour, not just aggregate reward.
- Compare reward ranking with independent correctness/preference labels.
- Test generalisation to held-out prompts.
- Inspect whether longer or more stylistically elaborate answers receive undeserved reward.
- Preserve examples where reward and actual quality disagree.

## Deliverables
- Reward specification.
- Reward/verifier implementation and unit tests.
- Adversarial test set.
- Reward-versus-quality analysis.
- Frozen evaluation protocol for later policy-optimisation experiments.

## Compute allocation
Laptop for deterministic reward functions, test cases, and analysis. Optional judge-model calls may use Colab/API only when their cost and limitations are documented.

## Completion gate
Demonstrate a reward failure, detect it with independent evaluation, and explain why increasing the reward score alone is not proof of better model behaviour.

## Framework assignment — reward interface audit (not a separate trainer week)

This module tests whether a reward/verifier measures the intended behaviour. Do not add an unrelated trainer run here.

1. Define a stable reward-function interface that accepts a prompt and completion and returns a documented score plus diagnostic metadata.
2. Test correct, incorrect, malformed, adversarial, overly verbose, and boundary-case outputs.
3. Inspect how the installed TRL `GRPOTrainer` accepts custom reward functions and map your interface to it without changing reward semantics.
4. Document reward scale, return type, missing-value handling, batch inputs, and combination rules if multiple rewards are used.
5. Save an integration test or adapter function for the GRPO module.

**Deliverable:** tested reward-function adapter and TRL integration note. The actual TRL GRPO training comparison belongs in the GRPO week.
