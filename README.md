# LLM Post-Training Lab

A practical, mathematics-first laboratory for learning how to post-train small language models. The curriculum moves from supervised fine-tuning (SFT) through parameter-efficient fine-tuning, reward modelling, reinforcement learning, preference optimisation, verifiable-reward training, interactive agent training through external harnesses and environments, distillation, and research reproduction.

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
| 07 | GRPO, RLVR, and interactive agent training | Train a policy from sampled task trajectories and environment feedback, using verifiable rewards where possible |
| 08 | Reward design and evaluation | Reward components, reward-hacking tests, and evaluation analysis |
| 09 | Knowledge distillation | A teacher/student experiment with measured student behaviour |
| 10 | Research reproduction | A clearly scoped reproduction of one paper's central idea |
| 11 | Hugging Face TRL comparison | Custom implementations compared with maintained trainer APIs |
| 12 | Final engineering project | An integrated, tested post-training laboratory and technical report |

The plan is a sequence of mastery milestones, not a deadline-driven checklist. Allow extra time when the derivations, tests, or evaluation are not yet understood.

## Training through agent harnesses and interactive environments

This is a **model-training topic**, not a second course on how to build AI agents. A separate agent course can cover agent architecture, planning, tool integration, orchestration, memory systems, and application engineering. Here, the question is: **how do we use an external harness and an interactive environment to generate experience, calculate learning signals, update a model, and measure whether its behaviour improves?**

The harness is treated as part of the training setup. It provides the model with observations, exposes a defined action/tool interface, executes actions, returns results, and records trajectories. The model is the policy being trained; the harness is not itself the learning algorithm.

### What this module will teach

1. **Training loop and boundaries**
   - Separate the policy/model, environment, harness, reward function, trainer, and evaluator.
   - Trace one complete interaction: observation → model action → harness execution → environment result → next observation.
   - Define episode boundaries, timeouts, resets, tool errors, and terminal success/failure.
   - Understand which tokens belong to the model's action and which text is supplied by the environment.

2. **Trajectory collection**
   - Record prompts/observations, generated actions, tool calls, tool outputs, intermediate states, terminal outcomes, and rewards.
   - Represent multi-step episodes and convert them into training examples.
   - Collect on-policy rollouts from the current model and distinguish them from offline demonstrations or replayed trajectories.
   - Handle truncation, failed tool calls, invalid actions, and incomplete episodes without silently labelling them as success.

3. **Learning from interaction**
   - Turn successful trajectories into supervised demonstrations for behavioural cloning or SFT.
   - Use outcome rewards and, where justified, step-level/process rewards.
   - Apply policy-gradient methods, PPO, and GRPO-style updates to interactive rollouts.
   - Understand online training versus offline training, rollout freshness, reference policies, and why changing the policy changes the data it generates.
   - Compare outcome-based learning with imitation of demonstrations.

4. **Reward and verification**
   - Build deterministic task verifiers when the environment exposes objectively checkable outcomes.
   - Design reward functions for task completion, valid tool use, constraints, partial progress, and efficiency.
   - Detect reward hacking, shortcut behaviour, reward sparsity, and misleading intermediate signals.
   - Keep reward calculation separate from the model's natural-language claims about success.

5. **Controlled experiments**
   - Start with a small deterministic environment and a narrow action space before attempting complex browser or coding tasks.
   - Compare a base/instruction model, SFT on successful trajectories, and an RL-updated policy.
   - Measure task success, number of steps, invalid-action rate, tool-call correctness, and recovery after errors.
   - Evaluate on held-out tasks and environment variations, not only the exact scenarios used for training.

### Practical progression

- **First:** build a tiny text-based environment with a few states, actions, and objectively verifiable goals. Implement the harness contract and trajectory logger.
- **Next:** collect expert or scripted demonstrations and fine-tune a small policy with SFT.
- **Then:** sample trajectories from the policy, score terminal outcomes with a verifier, and implement a small policy-gradient update. Progress to PPO or GRPO only after the rollout and reward pipeline is tested.
- **Finally:** compare policies on held-out tasks and analyse failures, including cases where the agent appears successful in text but did not complete the environment task.

The aim is to learn the mechanics of **training models through interaction**: rollout generation, trajectory datasets, reward assignment, policy updates, and evaluation. It is not to reproduce a production-grade agent framework or to cover every agent-building topic.

### Expected deliverables

- A documented, minimal harness/environment interface.
- A trajectory schema and logger with example episodes.
- A deterministic verifier and reward implementation.
- An SFT-from-demonstrations experiment.
- An interactive policy-optimisation experiment using a small environment.
- A comparison report covering baselines, held-out task success, failure modes, and reward-hacking checks.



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
