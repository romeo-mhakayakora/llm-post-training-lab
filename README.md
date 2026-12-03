# LLM Post-Training Lab

A practical, mathematics-first laboratory for learning how to post-train small language models. The curriculum moves from supervised fine-tuning (SFT) through parameter-efficient fine-tuning, reward modelling, reinforcement learning, preference optimisation, verifiable-reward training, distillation, and research reproduction.

> **Scope:** This repository focuses on training and evaluating models. It deliberately excludes inference optimisation and quantisation, which are separate learning tracks.

## Learning philosophy

Every major method should be understood at three levels:

1. **Theory:** explain the objective, assumptions, equations, and failure modes.
2. **From-scratch implementation:** implement the core loss or algorithm in small, inspectable PyTorch code before relying on a high-level trainer.
3. **Controlled experiment:** train a small model, evaluate it against a baseline, inspect failures, and write down what the results do and do not establish.

Do not treat a successful training run as proof of improvement. Keep fixed evaluation data, record configurations and random seeds, compare against baselines, and inspect examples as well as aggregate metrics.

## Hardware strategy

- Use the laptop for reading, mathematical derivations, dataset inspection, CPU-sized unit tests, and small algorithm implementations.
- Use a Colab GPU runtime for model fine-tuning and experiments that exceed local memory.
- Inspect the actual GPU model and available VRAM at the start of each session; runtime hardware varies.
- Begin with short sequence lengths and small microbatches. Use gradient accumulation, LoRA/QLoRA where appropriate, and gradient checkpointing when supported.
- Save checkpoints and experiment metadata to persistent storage. Make runs resumable.
- Never assume a model fits merely because its weights fit. Training also requires activations, gradients, optimiser states, and temporary memory.

## Model progression

| Purpose | Starting model |
|---|---|
| Tiny algorithm and debugging experiments | [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) |
| Small teacher/student and SFT experiments | [SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M) |
| Main post-training model | [Qwen2.5-0.5B Base](https://huggingface.co/Qwen/Qwen2.5-0.5B) |
| Instruction-following and RL experiments | [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) |
| Scale-up validation for selected experiments | [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B) |

Start with 0.5B-scale experiments. Repeat only selected, well-understood experiments at 1.5B; do not make every week depend on a large run. Check each model's licence and usage conditions before use.

## Twelve-week curriculum

| Week | Topic | Main outcome |
|---|---|---|
| 00 | Foundations and experimental setup | Reproducible environment, data and evaluation conventions |
| 01 | Supervised fine-tuning | A small instruction-tuned model and a transparent causal-LM training loop |
| 02 | LoRA and PEFT | A manual LoRA layer, parameter accounting, and adapter fine-tuning |
| 03 | Reward modelling | A scalar reward model trained with pairwise preference comparisons |
| 04 | Reinforcement-learning foundations | Working MDP, return, policy-gradient, and REINFORCE implementations |
| 05 | PPO | A tested clipped-policy optimisation implementation in a small environment |
| 06 | Direct Preference Optimisation | A manual DPO loss and controlled preference-training experiment |
| 07 | GRPO and RL with verifiable rewards | A small group-relative optimisation experiment with an explicit verifier |
| 08 | Reward design and evaluation | Reward components, reward-hacking tests, and evaluation analysis |
| 09 | Knowledge distillation | A teacher/student experiment with measured student behaviour |
| 10 | Research reproduction | A clearly scoped reproduction of one paper's central idea |
| 11 | Hugging Face TRL comparison | Custom implementations compared with maintained trainer APIs |
| 12 | Final engineering project | An integrated, tested post-training laboratory and technical report |

The plan is a sequence of mastery milestones, not a deadline-driven checklist. Allow extra time when the derivations, tests, or evaluation are not yet understood.

## Repository structure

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
├── docs/
├── evaluations/
├── experiments/
├── reports/
├── README.md
├── RESOURCES.md
├── ROADMAP.md
└── requirements.txt
```

Each weekly folder should contain learning objectives, linked resources, conceptual notes, derivations, worked examples, implementation, tests, experiment instructions, evaluation, and a report template or completed report.

## Experiment standards

For every experiment, record:

- Research question and hypothesis
- Model identifier and exact revision where practical
- Dataset source, licence, filtering, splits, and sample counts
- Tokenizer and chat-template details
- Training configuration, seed, software versions, hardware, and runtime
- Baseline and evaluation procedure
- Training curves and relevant metrics
- Representative successes and failures
- Limitations, unexpected results, and next experiment

Never tune on the test set. Keep a validation set for model selection and a held-out test set for final reporting. For preference and reward experiments, inspect pair quality and reward-model behaviour; for RL experiments, inspect sampled trajectories and reward distributions.

## Completion standard

By the end, the lab should demonstrate that you can explain and implement the central mechanics of SFT, LoRA, reward modelling, REINFORCE, PPO, DPO, GRPO/RLVR, and distillation; run controlled experiments on resource-conscious models; evaluate improvements and regressions; diagnose common failure modes; and communicate findings in reproducible technical reports.

See [ROADMAP.md](ROADMAP.md) for the detailed week-by-week plan and [RESOURCES.md](RESOURCES.md) for the curated courses, papers, datasets, models, and documentation.
