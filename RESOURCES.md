# Curated Resources for LLM Post-Training

Use the [12-week roadmap](ROADMAP.md) to decide when to study each resource. Do not try to consume everything before implementing. Start with the resource for the current topic, derive or implement its central idea, and then use papers and documentation to resolve specific questions.

This list is limited to resources that support **post-training language models**. General RL resources may be used only to clarify mathematical background; they are not standalone course assignments.

## Courses and lecture material

| Resource | Best use |
|---|---|
| [Stanford MS&E 319](https://web.stanford.edu/class/msande319/) | SFT, reward modelling, preference optimisation, distillation, and post-training foundations |
| [Stanford CS336](https://cs336.stanford.edu/) | Language-model internals and advanced training context |
| [Yale CPSC 4880/5880](https://nlp.cs.yale.edu/cpsc4880/schedule/) | LLM post-training, RLHF, reasoning, and evaluation topics; verify current lecture schedule |
| [DeepLearning.AI: Post-training of LLMs](https://www.deeplearning.ai/courses/post-training-of-llms) | Guided post-training workflow |
| [DeepLearning.AI: Intro to Post-training](https://www.deeplearning.ai/courses/fine-tuning-and-reinforcement-learning-for-llms-intro-to-post-training) | Introductory fine-tuning and LLM-specific RL |
| [OpenAI Spinning Up](https://spinningup.openai.com/en/latest/) | Optional mathematical background for policy gradients/PPO only; do not follow its generic environment projects as part of this course |

## Core papers

| Topic | Paper |
|---|---|
| Instruction tuning / RLHF | [Training language models to follow instructions with human feedback (InstructGPT)](https://arxiv.org/abs/2203.02155) |
| Preference learning / reward modelling | [Learning to Summarize from Human Feedback](https://arxiv.org/abs/2009.01325) |
| LoRA | [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) |
| PPO | [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) |
| DPO | [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) |
| IPO | [A General Theoretical Paradigm to Understand Learning from Human Preferences](https://arxiv.org/abs/2310.12036) |
| KTO | [KTO: Model Alignment as Prospect Theoretic Optimization](https://arxiv.org/abs/2402.01306) |
| SimPO | [SimPO: Simple Preference Optimization with a Reference-Free Reward](https://arxiv.org/abs/2405.14734) |
| GRPO / mathematical reasoning | [DeepSeekMath](https://arxiv.org/abs/2402.03300) |
| Reasoning post-training | [DeepSeek-R1](https://arxiv.org/abs/2501.12948) |
| GRPO analysis | [Dr. GRPO](https://arxiv.org/abs/2503.20783) |
| Group sequence optimisation | [GSPO](https://arxiv.org/abs/2507.18071) |
| Distillation | [MiniLLM](https://arxiv.org/abs/2306.08543) |
| Evaluation of reward models | [RewardBench](https://arxiv.org/abs/2403.13787) |

For methods with rapidly evolving implementations, read the original paper and inspect the current implementation rather than relying on a secondary summary. Verify bibliographic details before citing a paper in a report.

## Datasets

Always inspect the current dataset card, licence, schema, configuration, and terms before downloading or using data. Dataset contents and configurations may change.

| Dataset/source | Use in this lab | Cautions |
|---|---|---|
| [Capybara](https://huggingface.co/datasets/trl-lib/Capybara) | Candidate small instruction SFT subset | Inspect quality, provenance, and licence; small subsets do not support broad capability claims |
| [UltraFeedback Binarized](https://huggingface.co/datasets/trl-lib/ultrafeedback_binarized) | Chosen/rejected preference pairs | Inspect pair construction, annotator/judge provenance, and preference noise |
| [Anthropic HH-RLHF](https://huggingface.co/datasets/Anthropic/hh-rlhf) | Historical pairwise preference/reward modelling study | Do not assume labels are noise-free, current, or representative of all user preferences |
| [DeepMath-103K](https://huggingface.co/datasets/trl-lib/DeepMath-103K) | Optional mathematical reasoning/RLVR sample | Begin with synthetic verified tasks; inspect schema and quality |
| Synthetic arithmetic tasks | First deterministic-verifier dataset for RLVR | Document generator, difficulty tiers, answer keys, and independent verifier tests |

### Data handling rules

- Keep train, validation, and test sets separate at the prompt/task level.
- Record source, configuration, revision/date, licence, filtering, and exact sample counts.
- Deduplicate before splitting where appropriate to reduce leakage.
- Inspect examples manually, not only aggregate dataset statistics.
- Never use the test set for prompt, reward, or hyperparameter tuning.
- For synthetic arithmetic, calibrate difficulty against the base policy and inspect each tier.
- Treat small dataset caps as teaching subsets, not benchmark-quality evaluation sets.

## Models

| Model | Intended role |
|---|---|
| [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) | Debugging, tiny experiments, and loss mechanics |
| [SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M) | Small SFT and distillation experiments |
| [Qwen2.5-0.5B Base](https://huggingface.co/Qwen/Qwen2.5-0.5B) | Candidate base model for SFT |
| [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | Candidate instruction policy for preference/RL experiments |
| [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B) | Selected scale-up validation only |

Check the exact model card, revision, licence, architecture, and tokenizer/chat-template behaviour before training. Prefer the same model family and starting checkpoint when comparing post-training algorithms. A base model and an instruction model are not interchangeable experimental baselines.

## Framework and implementation documentation

- [PyTorch](https://pytorch.org/docs/stable/index.html)
- [Transformers](https://huggingface.co/docs/transformers/index)
- [Datasets](https://huggingface.co/docs/datasets/index)
- [PEFT](https://huggingface.co/docs/peft/index)
- [TRL](https://huggingface.co/docs/trl/index)
- [Accelerate](https://huggingface.co/docs/accelerate/index)
- [Hugging Face Hub](https://huggingface.co/docs/huggingface_hub/index)
- [Google Colab](https://colab.research.google.com/)

TRL is useful for comparing custom implementations with maintained trainer APIs. Pin versions: trainer APIs, config names, and supported algorithms change. Record installed versions in every report.

## How TRL is used in this course

TRL is the **single primary post-training framework** for the framework-comparison stage. It is not used to skip the from-scratch PyTorch implementation. For each applicable method, first implement and test the core mechanics, then use the corresponding TRL workflow, and finally compare held-out behaviour, configurations, defaults, resource use, and abstractions.

Typical routes are `SFTTrainer` for SFT, `SFTTrainer` with PEFT for LoRA, `RewardTrainer` for reward modelling, `DPOTrainer` for DPO, and `GRPOTrainer` for GRPO with a custom reward function. RLVR is a verifier/reward design, not its own trainer; rejection sampling is custom generation/selection followed by SFT. REINFORCE has no assumed one-to-one trainer route, and PPO/distillation support must be checked against the exact pinned TRL release before planning a framework run. Where no suitable trainer exists, keep the custom implementation and document the closest supported comparison honestly.

Do not add multiple competing post-training frameworks to this curriculum. Pin compatible versions of TRL, Transformers, PEFT, and Accelerate; record them in each experiment because APIs and supported trainers evolve.

## Evaluation and statistical practice

- [IFEval](https://arxiv.org/abs/2311.07911) — instruction-following evaluation with verifiable constraints.
- [GSM8K](https://arxiv.org/abs/2110.14168) — grade-school mathematical reasoning; use a documented subset and verify answer extraction.
- [MMLU](https://arxiv.org/abs/2009.03300) — broad knowledge evaluation; a tiny subset is only a diagnostic, not a representative benchmark.
- [RewardBench](https://arxiv.org/abs/2403.13787) — reward-model evaluation.
- Use paired prompt comparisons, bootstrap confidence intervals, multiple seeds where feasible, and qualitative error analysis. Explain limitations when sample sizes are small.

## Resource-conscious experiment policy

1. Prototype equations and loss functions on tiny tensors before loading a model.
2. Run CPU smoke tests and unit tests before GPU jobs.
3. Start with a 135M or 0.5B model and a small, documented data subset.
4. Inspect available GPU and VRAM; never assume a Colab runtime type.
5. Reduce sequence length and microbatch size before abandoning an experiment.
6. Use gradient accumulation when a larger effective batch is needed.
7. Use LoRA/QLoRA where suitable; understand exactly which parameters are frozen and trained.
8. Save checkpoints, configs, seeds, logs, and evaluation outputs to persistent storage; test resume.
9. Scale selected validated experiments to 1.5B only when the smaller experiment is understood.
10. Report actual hardware, runtime, memory observations, and limitations.

## Scope reminder

This resource list supports training and evaluating language-model parameters after pretraining. It does not prescribe general-purpose agent development, generic RL environments, inference serving, or quantization projects.
