# LLM Post-Training Lab

A practical, mathematics-first course for understanding and implementing **post-training of pretrained language models**. The focus is how model parameters are updated after pretraining to improve instruction following, response quality, preference alignment, reasoning on defined tasks, and reliability under measurable objectives.

This is an LLM post-training course—not a general reinforcement-learning course and not an AI-agent engineering course.

> **In scope:** data curation, supervised fine-tuning (SFT), LoRA/PEFT, preference learning, reward modelling, KL-regularised policy optimisation, LLM-specific policy gradients and PPO, DPO and selected variants, RL with verifiable rewards (RLVR), GRPO, rejection sampling, iterative SFT, distillation, evaluation, and research reproduction.
>
> **Out of scope:** generic CartPole/gridworld projects, general agent architecture/orchestration, standalone tool-runtime engineering, inference serving/optimisation, and quantization.

## The central question

**How do we change the parameters of a pretrained language model through post-training, and how do we determine whether those changes genuinely improve it?**

Each method is studied through three connected layers:

1. **Theory:** objective functions, assumptions, derivations, optimisation dynamics, and failure modes.
2. **Inspectable implementation:** implement core data transformations, log-probability calculations, losses, and update steps in PyTorch before relying on trainer abstractions.
3. **Controlled experiment:** adapt a small language model, compare it with a baseline, evaluate on held-out prompts, inspect failures, and report limitations and uncertainty.

## Duration: 12 core weeks, with flexible deep dives

The course has **12 core weeks**, not a fixed 20-week schedule. SFT and other comparatively direct methods should move efficiently. More difficult topics—especially DPO derivation, PPO, RLVR/GRPO, and rollout mechanics—can take additional study time if the learner needs it.

The deep dives are extensions of the relevant week, not mandatory extra weeks for every topic. Do not spend extra weeks stretching SFT once its objectives, masking, implementation, and evaluation are understood.

## Hardware and compute strategy

- Use the laptop for reading, derivations, dataset inspection, preprocessing, CPU unit tests, small tensor experiments, and result analysis.
- Use Colab GPU runtimes for model fine-tuning, generation-heavy experiments, reward-model experiments, and policy optimisation when needed.
- Inspect the actual GPU model and available VRAM at the start of each session; runtime hardware varies.
- Start with small models, short contexts, small microbatches, gradient accumulation, LoRA/QLoRA where appropriate, and gradient checkpointing when supported.
- Save checkpoints, configs, seeds, logs, and evaluation outputs to persistent storage. Test checkpoint resume.
- Model weights fitting in memory does not mean training will fit: activations, gradients, optimiser states, reference-model copies, and temporary buffers also consume memory.
- Never report an experiment as successful solely because training loss or reward increased.

## Model progression

| Purpose | Candidate model |
|---|---|
| Tensor/loss debugging and tiny experiments | SmolLM2-135M |
| Small SFT and distillation experiments | SmolLM2-360M |
| Main base model for SFT | Qwen2.5-0.5B Base |
| Preference/RL policy | A compatible instruction-tuned or documented SFT checkpoint |
| Selected scale-up checks | Qwen2.5-1.5B |

These are candidates, not mandatory dependencies. Before use, inspect the model card, licence, tokenizer, chat template, architecture support, and exact revision. Keep the starting checkpoint consistent in controlled algorithm comparisons.

## 12-week core curriculum

| Week | Topic | Main outcome | Extension if needed |
|---:|---|---|---|
| 00 | Foundations and evaluation baseline | Understand causal-LM training, token/sequence log probabilities, and baseline evaluation | More tensor-level exercises only if masks/log probabilities are unclear |
| 01 | Data curation and SFT | Curate a small instruction dataset and run a transparent SFT experiment | Usually no extension; move on once the training loop and masking are correct |
| 02 | LoRA and SFT data strategies | Implement LoRA and compare data/target construction choices | Optional LoRA rank/target-module ablation |
| 03 | Preference data and reward modelling | Inspect preference pairs and train a pairwise reward model | Optional reward-model calibration and bias analysis |
| 04 | KL-regularised optimisation and DPO derivation | Derive the optimal-policy relationship and DPO objective | Deep dive into assumptions, Bradley–Terry preferences, and KL constraints |
| 05 | DPO implementation and variants | Implement DPO; understand IPO, KTO, and SimPO | Extend for variant loss implementations and controlled comparisons |
| 06 | Policy gradients for language models | Derive and implement REINFORCE over generated token sequences | Optional variance-reduction and credit-assignment experiments |
| 07 | PPO for LLM post-training | Understand token ratios, clipping, value/advantage, and reference KL | **Likely extension:** GAE, rollout bookkeeping, and a small end-to-end PPO update |
| 08 | Reward design and RLVR | Validate rewards/verifiers and build a narrow verifiable language task | Optional difficulty calibration and reward-hacking test suite |
| 09 | GRPO | Implement group-relative advantages and the LLM GRPO loss | **Likely extension:** group-size, length-bias, Dr. GRPO, and GSPO analysis |
| 10 | Rollouts, rejection sampling, and iterative SFT | Understand rollout provenance and train from selected completions | Optional rollout staleness and best-of-N experiments |
| 11 | Distillation, statistical evaluation, and final study | Complete a reproducible post-training comparison and report | Extend the final project rather than adding unrelated topics |

## What makes the difficult modules longer?

- **DPO:** the derivation connects KL-regularised reward optimisation, the optimal policy, and pairwise preference modelling. Understanding this algebra is more important than memorising the final loss.
- **PPO:** several moving parts must be distinguished: old/current policy, token-level ratios, clipping, advantages, value estimates, reference KL, and rollout data.
- **RLVR/GRPO:** verifier correctness, task difficulty, group sampling, reward sparsity, advantage normalisation, and length effects all influence the learning signal.
- **Rollout systems:** stale samples, sequence/token reductions, masks, and generation provenance can invalidate otherwise correct loss code.

## Experiment standards

Every experiment must record:

- Research question, hypothesis, and intended behavioural change.
- Model identifier, tokenizer, chat template, and exact revision where practical.
- Dataset source, licence, filtering, deduplication, splits, and sample counts.
- Training configuration, random seed, software versions, hardware, and runtime.
- Baseline, validation procedure, and held-out evaluation procedure.
- Training curves and method-specific metrics.
- Multiple seeds or an explicit explanation of why only one run was feasible.
- Representative successes, failures, and examples of reward/evaluation disagreement.
- Limitations, uncertainty, and claims the experiment does **not** support.

Keep test data untouched during model, prompt, reward, and hyperparameter selection. For small evaluation sets, report counts and uncertainty rather than presenting tiny score differences as conclusive.

## Repository structure

The repository folders are organised by method. The 12-week schedule groups related methods into a compact progression; a folder or README is a learning guide, not evidence that an implementation or experiment has already been completed.

```text
.
├── 00-foundations/
├── 01-supervised-fine-tuning/
├── 02-lora/
├── 03-reward-modeling/
├── 04-reinforcement-learning/
├── 05-ppo/
├── 06-dpo/
├── 07-grpo-rlvr/
├── 08-reward-design/
├── 09-knowledge-distillation/
├── 10-research-reproduction/
├── 11-trl-comparison/
├── 12-final-project/
├── datasets/
├── evaluations/
├── experiments/
├── reports/
├── docs/
├── README.md
├── ROADMAP.md
├── RESOURCES.md
└── requirements.txt
```

## Completion standard

By the end, you should be able to explain and implement SFT, LoRA, reward modelling, KL-regularised policy optimisation, LLM-specific REINFORCE/PPO, DPO and selected variants, RLVR/GRPO, rejection sampling, iterative SFT, and distillation. You should also be able to design a defensible evaluation, diagnose common post-training failures, and communicate results in reproducible technical reports.

See [ROADMAP.md](ROADMAP.md) for the detailed 12-week plan and flexible extensions, and [RESOURCES.md](RESOURCES.md) for papers, datasets, models, courses, and implementation references.
