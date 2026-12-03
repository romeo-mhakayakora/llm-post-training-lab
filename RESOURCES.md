# Curated Resources

Use the roadmap to decide when to study each resource. Do not try to consume every resource before implementing anything. Prefer the core resource for the current week, then use papers and documentation to resolve specific questions.

## Courses and lecture material

| Resource | Best use |
|---|---|
| [Stanford MS&E 319](https://web.stanford.edu/class/msande319/) | Core post-training lectures: SFT, reward modelling, preference optimisation, distillation |
| [Stanford CS336](https://cs336.stanford.edu/) | Language-model internals and advanced training context |
| [Yale CPSC 4880/5880](https://nlp.cs.yale.edu/cpsc4880/schedule/) | Post-training, RLHF, reasoning and evaluation topics |
| [DeepLearning.AI: Post-training of LLMs](https://www.deeplearning.ai/courses/post-training-of-llms) | Guided post-training workflow |
| [DeepLearning.AI: Intro to Post-training](https://www.deeplearning.ai/courses/fine-tuning-and-reinforcement-learning-for-llms-intro-to-post-training) | Introductory fine-tuning and RL concepts |
| [DeepLearning.AI Reinforcement Learning Specialization](https://www.deeplearning.ai/specializations/reinforcement-learning) | RL foundations and policy-gradient intuition |
| [OpenAI Spinning Up](https://spinningup.openai.com/en/latest/) | Clear RL algorithm explanations and reference implementations |

## Papers

| Topic | Paper |
|---|---|
| Instruction tuning / RLHF | [Training language models to follow instructions with human feedback (InstructGPT)](https://arxiv.org/abs/2203.02155) |
| Constitutional AI | [Constitutional AI](https://arxiv.org/abs/2212.08073) |
| LoRA | [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) |
| PPO | [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) |
| DPO | [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) |
| GRPO / mathematical reasoning | [DeepSeekMath](https://arxiv.org/abs/2402.03300) |
| Reasoning post-training | [DeepSeek-R1](https://arxiv.org/abs/2501.12948) |
| Distillation | [Generalized Knowledge Distillation](https://arxiv.org/abs/2306.13649) |
| Distillation | [MiniLLM](https://arxiv.org/abs/2306.08543) |
| GRPO analysis | [Dr. GRPO](https://arxiv.org/abs/2503.20783) |
| Group sequence optimisation | [GSPO](https://arxiv.org/abs/2507.18071) |

## Datasets

Always inspect the current dataset card, licence, schema, and terms before downloading or using data. Dataset contents and configurations may change.

| Dataset | Use in this lab |
|---|---|
| [Capybara](https://huggingface.co/datasets/trl-lib/Capybara) | Small instruction SFT subset |
| [UltraFeedback Binarized](https://huggingface.co/datasets/trl-lib/ultrafeedback_binarized) | Chosen/rejected preference pairs for DPO |
| [Anthropic HH-RLHF](https://huggingface.co/datasets/Anthropic/hh-rlhf) | Pairwise reward modelling; begin with a narrow helpfulness subset |
| [DeepMath-103K](https://huggingface.co/datasets/trl-lib/DeepMath-103K) | Optional mathematical reasoning/RLVR sample after a synthetic baseline |
| Synthetic arithmetic tasks | First deterministic-verifier benchmark for RLVR |

### Data handling rules
- Keep train, validation, and test sets separate.
- Record the source, configuration, revision/date, licence, filters, and exact sample counts.
- Deduplicate before splitting where appropriate to avoid leakage.
- Inspect examples manually, not only aggregate dataset statistics.
- Do not use the test set for prompt, reward, or hyperparameter tuning.
- Synthetic data should have independently checked answers and a documented generator.

## Models

| Model | Intended role |
|---|---|
| [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) | Debugging, tiny experiments, algorithm mechanics |
| [SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M) | Small SFT and distillation teacher |
| [Qwen2.5-0.5B Base](https://huggingface.co/Qwen/Qwen2.5-0.5B) | Main base model for SFT |
| [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | Preference/RL experiments where an instruction policy is needed |
| [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B) | Selected scale-up validation only |

Check the exact model card, revision, licence, and tokenizer/chat-template behaviour before training. Do not assume a base model and instruct model are interchangeable.

## Framework and engineering documentation

- [PyTorch](https://pytorch.org/docs/stable/index.html)
- [Transformers](https://huggingface.co/docs/transformers/index)
- [Datasets](https://huggingface.co/docs/datasets/index)
- [PEFT](https://huggingface.co/docs/peft/index)
- [TRL](https://huggingface.co/docs/trl/index)
- [Accelerate](https://huggingface.co/docs/accelerate/index)
- [Hugging Face Hub](https://huggingface.co/docs/huggingface_hub/index)
- [Google Colab](https://colab.research.google.com/)

Pin versions for experiments, especially TRL, because trainer APIs and configuration names change. Record the installed versions in every report.

## Resource-conscious experiment policy

1. Prototype equations and loss functions on tiny tensors before loading a model.
2. Run CPU smoke tests before GPU jobs.
3. Start with a 135M or 0.5B model and a small data subset.
4. Inspect available GPU and VRAM; never assume a Colab runtime type.
5. Reduce sequence length and microbatch size before abandoning an experiment.
6. Use gradient accumulation when a larger effective batch is needed.
7. Use LoRA/QLoRA when suitable; understand what is frozen and what is trained.
8. Save checkpoints and logs to persistent storage and test resume.
9. Scale selected validated experiments to 1.5B; larger runs are optional.
10. Report actual hardware, runtime, memory observations, and limitations.

## Agent-harness training resources and scope

This repository studies harnesses as part of the training data-generation and interaction loop. It does not attempt to teach general agent application development.

The key learning objects are:
- environment state and observation;
- model-generated action;
- harness execution and tool result;
- trajectory/episode record;
- terminal verifier and reward;
- SFT or policy-gradient update;
- held-out task evaluation.

Start with a tiny deterministic environment implemented locally. Do not begin with a browser/computer-use benchmark or a complex external agent framework. The objective is to understand the causal path from environment interaction to model parameter updates.
