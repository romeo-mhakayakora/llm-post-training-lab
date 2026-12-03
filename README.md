# LLM Post-Training Lab

A practical, mathematics-first laboratory for understanding and implementing **post-training of pretrained language models**. The course focuses on how model parameters are updated after pretraining to improve instruction following, response quality, preference alignment, reasoning on defined tasks, and reliability under measurable objectives.

This is an LLM training curriculum—not a general reinforcement-learning course and not an AI-agent engineering course.

> **In scope:** supervised fine-tuning (SFT), data curation, parameter-efficient fine-tuning, preference learning, reward modelling, KL-regularised policy optimisation, PPO for language models, DPO and its variants, reinforcement learning with verifiable rewards (RLVR), GRPO, rejection sampling, iterative SFT, distillation, evaluation, and research reproduction.
>
> **Out of scope:** generic CartPole/gridworld RL projects, general agent architecture/orchestration, standalone tool-runtime engineering, inference serving/optimisation, and quantization. These belong in separate learning tracks.

## The central question

**How do we change the parameters of a pretrained language model through post-training, and how do we determine whether those changes genuinely improve the model?**

Every method is studied through three connected layers:

1. **Theory:** objective functions, assumptions, derivations, optimisation dynamics, and failure modes.
2. **Inspectable implementation:** implement core data transformations, log-probability calculations, losses, and update steps in PyTorch before relying on trainer abstractions.
3. **Controlled experiment:** train or adapt a small language model, compare it with a clear baseline, evaluate on held-out prompts, inspect failures, and report uncertainty and limitations.

## Course duration

The curriculum is designed for **20 weeks**, at approximately 10–15 focused hours per week. It is mastery-based: advanced RL weeks may take longer, and a week is complete only when its derivations, tests, experiment, and report are done. The 20-week structure is deliberately more realistic than compressing every modern post-training method into 12 weeks.

## Hardware and compute strategy

- Use the laptop for reading, derivations, dataset inspection, preprocessing, CPU unit tests, small tensor experiments, and result analysis.
- Use a Colab GPU runtime for model fine-tuning, generation-heavy experiments, and policy optimisation when needed.
- Inspect the actual GPU model and available VRAM at the start of each session; runtime hardware varies.
- Start with small models, short contexts, small microbatches, gradient accumulation, LoRA/QLoRA where appropriate, and gradient checkpointing when supported.
- Save checkpoints, configs, seeds, logs, and evaluation outputs to persistent storage. Test checkpoint resume.
- Model weights fitting in memory does not mean training will fit: activations, gradients, optimiser states, reference-model copies, and temporary buffers also consume memory.
- Never report an experiment as successful solely because its training loss or reward increased.

## Model progression

| Purpose | Starting model |
|---|---|
| Tensor/loss debugging and tiny experiments | SmolLM2-135M |
| Small SFT and distillation experiments | SmolLM2-360M |
| Main base model for SFT | Qwen2.5-0.5B Base |
| Starting policy for preference/RL experiments | A documented small instruction-tuned checkpoint |
| Selected scale-up checks | Qwen2.5-1.5B |

Treat these as candidate models, not mandatory dependencies. Before use, inspect the current model card, licence, tokenizer, chat template, architecture support, and exact revision. Do not assume a base checkpoint and an instruction checkpoint are interchangeable. Use one consistent model family for controlled comparisons where possible.

## 20-week curriculum

| Week | Topic | Main outcome |
|---:|---|---|
| 00 | Foundations of LLM post-training | Understand causal-LM training, token-level log probabilities, and the post-training pipeline |
| 01 | Data curation and evaluation foundations | Build clean splits, inspect quality/leakage, and establish baseline evaluation with uncertainty |
| 02 | Supervised fine-tuning | Implement and run a transparent SFT loop |
| 03 | SFT data strategies and reasoning traces | Compare demonstration quality, completion-only loss, and carefully checked reasoning data |
| 04 | LoRA and PEFT | Implement low-rank adapters and compare them with full fine-tuning conceptually/experimentally |
| 05 | Preference data and reward modelling | Inspect preference pairs and train a pairwise reward model |
| 06 | KL-regularised RL for language models | Derive the constrained objective and connect reward maximisation to policy updates |
| 07 | REINFORCE and policy gradients for LMs | Implement sequence-level policy gradients using generated token sequences |
| 08 | PPO for LLM post-training | Understand and implement the language-model PPO update, including reference-policy KL control |
| 09 | Direct Preference Optimisation | Derive DPO and implement its sequence-level loss |
| 10 | DPO-family methods | Compare IPO, KTO, and SimPO and understand what changes in their assumptions/objectives |
| 11 | Reward design and reward-model evaluation | Test reward validity, reward hacking, judge reliability, and independent evaluation |
| 12 | RL with verifiable rewards | Build a language-model task/verifier loop with objectively checkable outcomes |
| 13 | GRPO and group-relative optimisation | Implement group sampling, relative advantages, and the GRPO objective for LMs |
| 14 | Rollout generation and training-system concerns | Study sampling throughput, policy freshness, off-policy staleness, masking, and sequence/token losses |
| 15 | Rejection sampling and iterative SFT | Train on selected model-generated completions and compare iterative data improvement |
| 16 | Knowledge distillation | Transfer behaviour from a stronger teacher to a smaller student |
| 17 | Post-training evaluation and statistical analysis | Use paired comparisons, bootstrap intervals, multiple seeds, and error analysis |
| 18 | Research reproduction | Reproduce a carefully scoped post-training result or central algorithmic claim |
| 19 | Final project | Deliver an end-to-end, reproducible LLM post-training study |

## Repository structure

The current folders are organised by method. The 20-week roadmap maps multiple weeks into a method folder where appropriate; it does not imply that unimplemented notebooks or experiments already exist.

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

## Completion standard

By the end, you should be able to explain and implement the core mechanics of SFT, LoRA, reward modelling, KL-regularised policy optimisation, LLM-specific REINFORCE/PPO, DPO and selected variants, RLVR/GRPO, rejection sampling, iterative SFT, and distillation. You should also be able to design a defensible evaluation, diagnose common post-training failures, and communicate results in reproducible technical reports.

See [ROADMAP.md](ROADMAP.md) for the detailed 20-week plan and [RESOURCES.md](RESOURCES.md) for papers, datasets, models, courses, and implementation references.
