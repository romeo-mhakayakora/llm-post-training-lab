# LLM Post-Training Lab

A practical, mathematics-grounded course for understanding and **building post-training systems for pretrained language models**. The aim is to learn the theory and then spend substantial time implementing, training, evaluating, debugging, and improving real small-scale language-model experiments.

This is an LLM post-training course—not a generic reinforcement-learning course and not an AI-agent architecture course.

> **In scope:** data curation, supervised fine-tuning (SFT), LoRA/PEFT, preference learning, reward modelling, KL-regularised optimisation, LLM-specific policy gradients and PPO, DPO and selected variants, RL with verifiable rewards (RLVR), GRPO, rejection sampling, iterative SFT, distillation, evaluation, and research reproduction.
>
> **Out of scope:** generic CartPole/gridworld projects, general agent architecture/orchestration, standalone tool-runtime engineering, inference serving/optimisation, and quantization as a separate course module.

## The central question

**How do we update a pretrained language model after pretraining, and how do we establish whether those parameter updates genuinely improve its behaviour?**

## Duration: 12 weeks

Theory is studied in its respective week, alongside substantial practical work. We are **not** compressing all theory into Week 1, and we are **not** spending most of the course passively reading.

Each week follows the same cycle:

1. Study the topic's concepts, mathematics, assumptions, and failure modes.
2. Implement important mechanics yourself in PyTorch.
3. Test tensor shapes, masks, token alignment, gradients, and edge cases.
4. Integrate the implementation with a pretrained language model.
5. Run a real small-scale training experiment that updates model parameters.
6. Evaluate against the starting checkpoint on held-out prompts/tasks.
7. Change meaningful variables, compare results, and debug failures.
8. Save code, configs, checkpoints/adapters, metrics, and a technical report.

A CPU smoke test or synthetic-tensor loss test is not a substitute for a real model-training run. This distinction is especially important for PPO, RLVR, and GRPO.

## The 12-week progression

| Week | Topic | Main practical outcome |
|---:|---|---|
| 00 | Foundations and evaluation baseline | Tested tokenisation, masking, causal-LM loss and log-probability utilities; fixed baseline evaluation suite |
| 01 | Supervised fine-tuning | Curated instruction dataset, working SFT pipeline, trained checkpoint/adapter, baseline comparison |
| 02 | LoRA and PEFT | Own LoRA layer, PEFT integration, rank/target-module experiments and parameter comparison |
| 03 | Preference data and reward modelling | Preference-data pipeline, trained pairwise reward model, ranking metrics and reward-failure analysis |
| 04 | KL regularisation and DPO foundations | Full derivation, tested KL/log-ratio calculations and DPO objective implementation |
| 05 | DPO and preference-optimisation variants | Custom DPO loss, real LoRA DPO run, beta/data-quality ablations and TRL comparison |
| 06 | Policy gradients / REINFORCE | Language-model rollouts, verifier rewards, sequence log probabilities and actual policy updates |
| 07 | PPO for LLMs | Rollout/value/advantage pipeline, tested PPO mechanics and a constrained real LLM PPO experiment |
| 08 | Reward design and RLVR | Task-generation/verifier harness, reward-hacking tests and actual verifiable-reward policy training |
| 09 | GRPO | Group sampling, relative advantages, tested loss and real small-model GRPO experiment |
| 10 | Rejection sampling and iterative SFT | Best-of-N selection, provenance-tracked synthetic dataset and another SFT iteration |
| 11 | Distillation and research reproduction | Trained student, teacher/student comparison and a small reproducible paper experiment |

## Required two-stage implementation approach

For every method that has a suitable maintained TRL trainer, complete **both stages**. The framework stage is an additional implementation and comparison—not a replacement for learning the mechanics.

- **Part A — From scratch (PyTorch):** implement the method's central data pipeline, objective/loss, masking and log-probability calculations, and training/update mechanics. Add unit tests, integrate with a small pretrained language model, run a genuine parameter-updating experiment, evaluate it, and perform at least one meaningful ablation.
- **Part B — Industry framework (TRL):** run the corresponding method with Hugging Face TRL (and PEFT where appropriate). Keep the starting checkpoint, data split, evaluation prompts, and as many training settings as possible aligned with Part A. Record the framework configuration and package versions.
- **Part C — Compare and explain:** compare implementation behaviour, metrics, stability, memory/runtime, and outputs. Explain what TRL abstracts away, which defaults matter, and any differences that prevent a perfectly controlled comparison.

TRL is the course's **one primary post-training framework**. Do not add multiple competing trainer frameworks. Some methods do not have a stable, directly corresponding TRL trainer in the installed release: for those, Part A remains the required implementation, and Part B becomes a documented comparison using supported TRL components or a closely related supported workflow. Never claim a framework reproduction that the installed version cannot run.

| Method/week | Part B framework route |
|---|---|
| Foundations (00) | Inspect the Transformers/TRL workflow and run a minimal trainer example; focus on understanding the data and training abstractions. |
| SFT (01) | TRL `SFTTrainer`. |
| LoRA (02) | TRL `SFTTrainer` with PEFT `LoraConfig`; compare against your own LoRA layer. |
| Reward modelling (03) | TRL `RewardTrainer`. |
| KL/DPO foundations (04) | Inspect TRL's DPO data flow and implementation after deriving and testing the objective yourself. |
| DPO (05) | TRL `DPOTrainer`. |
| REINFORCE (06) | No forced one-to-one trainer: retain your own policy-gradient loop; use supported TRL components only where useful and document the gap. |
| PPO (07) | Check the pinned TRL release before attempting a comparison. PPO support/API has changed across releases; if no suitable maintained trainer is available, compare the custom implementation with documented/reference components rather than claiming a TRL PPO run. |
| RLVR (08) | RLVR is a reward/task-design approach, not a unique trainer. Use your own task generator/verifier and policy update; where appropriate, pass the verifier reward function into the supported TRL GRPO workflow in Week 09. |
| GRPO (09) | TRL `GRPOTrainer` with a custom verifiable reward function. |
| Rejection sampling / iterative SFT (10) | Implement generation, scoring, selection, and provenance yourself; use `SFTTrainer` for the subsequent selected-data SFT run. |
| Distillation (11) | Use a TRL distillation trainer only if the pinned release supports the intended teacher/student setup; otherwise compare a custom PyTorch/Transformers implementation with TRL SFT on hard teacher-generated targets. |

**Comparison rule:** do not compare only training loss. Compare held-out task behaviour and representative outputs, and record differences in tokenisation/chat templates, loss masks, reductions, KL handling, sampling, batching, and defaults. Keep the same base checkpoint and data/evaluation splits wherever technically possible.

## Datasets, models, and tools

The course uses small, inspectable subsets rather than attempting to train on enormous datasets.

**Datasets**
- [Capybara](https://huggingface.co/datasets/trl-lib/Capybara) — instruction/SFT practice.
- [UltraFeedback Binarized](https://huggingface.co/datasets/trl-lib/ultrafeedback_binarized) — chosen/rejected preference pairs for reward modelling and DPO.
- [Anthropic HH-RLHF](https://huggingface.co/datasets/Anthropic/hh-rlhf) — optional alternative preference dataset.
- Synthetic arithmetic/structured-output tasks — deterministic rewards for REINFORCE, RLVR, and GRPO.
- [GSM8K](https://huggingface.co/datasets/openai/gsm8k) and [IFEval](https://github.com/google-research/ifeval) — optional held-out evaluation diagnostics.

Always inspect dataset cards, licences, schemas, revisions, provenance, and examples before use. Keep prompt/task-level train, validation, and test splits separate. The detailed dataset plan and recommended starter subset sizes are in [ROADMAP.md](ROADMAP.md).

**Model candidates**
- SmolLM2-135M — tiny debugging and loss mechanics.
- SmolLM2-360M — small SFT and distillation.
- Qwen2.5-0.5B Base — main candidate for controlled experiments.
- A compatible instruction-tuned or SFT checkpoint — preference/RL policy experiments.
- Qwen2.5-1.5B — optional scale-up only when compute permits.

Check model cards, licences, revisions, tokenizers, chat templates, and architecture support. Keep the starting checkpoint fixed during controlled comparisons.

**Software**
- Python, Jupyter/Colab, PyTorch
- Hugging Face Transformers and Datasets
- PEFT, TRL, Accelerate
- pytest, NumPy, pandas, matplotlib
- Weights & Biases or TensorBoard (optional; keep local CSV/JSON logs too)

## Compute strategy

- **Laptop:** data inspection/preparation, derivations, PyTorch loss code, unit tests, CPU smoke tests, and analysis.
- **Colab GPU:** actual fine-tuning, response generation, reward modelling, and policy optimisation when the available runtime supports it.
- Inspect the actual GPU and VRAM every session; do not assume a fixed Colab GPU.
- Start with small models, short sequence lengths, small microbatches, gradient accumulation, and LoRA/PEFT.
- Save checkpoints, configs, seeds, logs, and evaluation outputs to persistent storage; test checkpoint resume.
- Report actual hardware and limitations. Do not describe a smoke test as a completed training experiment.

## Experiment standards

Every run should record the research question, hypothesis, model revision, tokenizer/chat template, dataset revision/licence/splits, configuration, package versions, seed, hardware, training curves, baseline, held-out results, representative outputs, failures, limitations, and next experiment.

Keep evaluation prompts and generation settings fixed across checkpoint comparisons. Use multiple seeds when feasible and report uncertainty for small evaluation sets. A rise in training performance or reward alone does not prove behavioural improvement.

## Repository structure

The repository is organised by method and supporting experiment artefacts. A README or folder is a learning guide, not evidence that an implementation or experiment has already been completed.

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

See [ROADMAP.md](ROADMAP.md) for week-by-week study/build/run/measure/debug tasks and the dataset plan. See [RESOURCES.md](RESOURCES.md) for courses, papers, datasets, model cards, documentation, and evaluation references.
