# 12-Week LLM Post-Training Roadmap

This is a mastery-based plan. A week is complete when the derivations, implementation, tests, controlled experiment, and report are done—not merely when the videos have been watched.

## Operating constraints and workflow

- Target roughly 20–30 focused hours per week, adjusting when a method needs more time.
- Laptop: reading, derivations, dataset inspection, CPU unit tests, tiny PyTorch implementations, preprocessing, and analysis.
- Colab: GPU fine-tuning and model experiments. Inspect the runtime GPU and VRAM at the beginning of every session.
- Start with short contexts, small microbatches, gradient accumulation, LoRA/QLoRA, and checkpointing where appropriate.
- Save checkpoints, configs, seeds, logs, and evaluation outputs to persistent storage.
- Never assume a model fits because its weights fit. Activations, gradients, optimiser states, and temporary buffers add memory.
- Keep inference optimisation and quantization outside this curriculum; those are separate learning tracks.

## Model and data progression

| Role | Model/data |
|---|---|
| Debugging and algorithm mechanics | SmolLM2-135M |
| Small SFT and teacher/student work | SmolLM2-360M |
| Main base policy | Qwen2.5-0.5B Base |
| Instruction policy for preference/RL experiments | Qwen2.5-0.5B-Instruct |
| Selected scale-up checks | Qwen2.5-1.5B |
| Optional stretch only | Qwen2.5-3B |

Begin at 0.5B or below. Repeat selected experiments at 1.5B only after the smaller experiment is understood and stable. Do not make every week dependent on a large GPU run.

Suggested initial dataset caps (inspect the dataset and license before use):
- Capybara SFT: about 1,000 train / 100 validation / 100 test examples.
- UltraFeedback Binarized: about 1,500 preference pairs train / 150 validation / 150 test.
- Anthropic HH-RLHF helpfulness subset: about 2,000 pairs train / 200 validation.
- Synthetic arithmetic RLVR: about 500 prompts initially, with deterministic answer checking.
- DeepMath-103K: sample 500–1,000 only after the synthetic verifier works.
- Distillation: about 500 teacher-generated examples, manually or automatically quality-checked.

These are experimental starting caps, not claims about the canonical dataset sizes. Record exact selected counts, filtering, source revisions, and licenses.

---

## Week 00 — Foundations and reproducible setup

**Goal:** establish the mental model and experiment discipline required for every later week.

### Study
- Pretraining versus post-training; base versus instruction-tuned models.
- Tokenizers, special tokens, chat templates, causal attention, logits, labels, and sequence loss.
- Dataset records, splits, leakage, deduplication, licences, and data quality.
- Training loop anatomy: forward pass, loss, backward pass, optimiser step, scheduler, checkpoint.
- Evaluation versus training loss; baseline, validation, held-out test, and reproducibility.

### Derivations and worked exercises
- Trace a short text through tokenization and next-token targets.
- Write the shifted causal-LM target sequence for a tiny example.
- Calculate a small cross-entropy loss by hand from supplied probabilities.
- Explain why padding tokens must not contribute to the loss.

### Build
- Python environment and Jupyter kernel.
- Dataset inspection script that prints schema, examples, lengths, and missing fields.
- Tiny PyTorch next-token model or tensor exercise.
- Experiment config and metadata logger.
- Unit tests for token/label alignment and train/validation/test separation.

### Resources
- Stanford MS&E 319: https://web.stanford.edu/class/msande319/
- Hugging Face Transformers: https://huggingface.co/docs/transformers/index
- PyTorch tutorials: https://pytorch.org/tutorials/

### Deliverables
- Environment and version report.
- Dataset card for the selected subset.
- One-page explanation of the causal-LM training loop.
- Passing tests for data splits and label masking.

### Completion gate
You can explain every tensor in a causal-LM batch and trace one training step without relying on a Trainer abstraction.

---

## Week 01 — Supervised Fine-Tuning (SFT)

**Goal:** turn a base model into a model that follows a narrow instruction format.

### Study
- Instruction tuning and supervised demonstrations.
- Chat templates and role markers.
- Teacher forcing and autoregressive next-token prediction.
- Causal language-model cross-entropy.
- Padding masks, attention masks, shifted labels, and loss masking.
- Overfitting, learning curves, and small-data limitations.

### Derivations
- Derive next-token prediction from a token sequence.
- Show why logits at position t predict token t+1.
- Calculate cross-entropy for a tiny vocabulary example.
- Explain ignored labels and why prompt tokens may be masked in completion-only training.

### Build from scratch
- Load and inspect a small instruction dataset.
- Apply the model's chat template and tokenize examples.
- Construct labels and masks; print several decoded batches.
- Implement causal-LM loss and a minimal training loop.
- Add validation loss, checkpoint saving, and resume support.

### Model experiment
- Main: Qwen2.5-0.5B Base with a small Capybara subset.
- Debug on SmolLM2-135M before GPU training.
- Compare base and SFT outputs on a fixed held-out prompt set.

### Evaluation
- Validation loss and token-level metrics.
- Blind qualitative rubric: instruction adherence, correctness, completeness, format.
- Inspect memorization, verbosity, truncation, and catastrophic regressions.

### Deliverables
- SFT checkpoint or adapter.
- Reproducible config and logs.
- Before/after evaluation set and report.

### Resources
- Stanford MS&E 319 lecture 11: https://web.stanford.edu/class/msande319/
- DeepLearning.AI Post-training of LLMs: https://www.deeplearning.ai/courses/post-training-of-llms
- InstructGPT: https://arxiv.org/abs/2203.02155

### Completion gate
You can explain and test the template → tokenization → labels → loss pipeline and reproduce the SFT run.

---

## Week 02 — LoRA and Parameter-Efficient Fine-Tuning

**Goal:** understand and implement low-rank adaptation before using PEFT abstractions.

### Study
- Frozen base weights and trainable adapters.
- Low-rank factorisation, rank, scaling, target modules, and adapter initialisation.
- Parameter counts and memory implications.
- LoRA versus full fine-tuning; QLoRA conceptually.
- Adapter save/load and merge semantics.

### Derivations
For a weight matrix W with shape (out_features, in_features), use:
- A with shape (r, in_features)
- B with shape (out_features, r)
- W' = W + (alpha/r) BA

Derive the trainable parameter count r(in_features + out_features), compare with the full matrix count, and calculate examples for several ranks. Explain the shapes through a forward pass.

### Build from scratch
- Implement a LoRALinear module in PyTorch.
- Test output equivalence when the adapter contribution is zero.
- Test gradient flow: base weights frozen, adapter weights trainable.
- Compare ranks 2, 4, 8, and 16.
- Compare manual implementation with Hugging Face PEFT.

### Experiment
- Use the Week 01 task and fixed evaluation set.
- Compare full fine-tuning if affordable, LoRA ranks, and frozen baseline.
- Record trainable parameter count, train time, peak memory if available, and task quality.

### Resources
- LoRA paper: https://arxiv.org/abs/2106.09685
- PEFT docs: https://huggingface.co/docs/peft/index
- Stanford MS&E 319: https://web.stanford.edu/class/msande319/

### Deliverables
Manual LoRA module, unit tests, PEFT comparison, parameter-count table, and report.

### Completion gate
You can derive the adapter dimensions and explain why a low-rank update can reduce trainable parameters.

---

## Week 03 — Reward Modelling

**Goal:** learn a scalar reward model from pairwise human preferences.

### Study
- Preference pairs: chosen and rejected responses.
- Reward-model architecture and scalar scoring.
- Bradley–Terry preference model.
- Pairwise ranking loss and reward margins.
- Reward-model overfitting, length bias, position bias, and distribution shift.

### Derivations
- P(chosen > rejected) = sigmoid(r_chosen - r_rejected).
- L = -log sigmoid(r_chosen - r_rejected).
- Work through numerical reward differences and the effect on loss.
- Explain why reward values are relative and not automatically calibrated probabilities.

### Build from scratch
- Inspect a small HH-RLHF helpfulness subset.
- Build chosen/rejected token batches.
- Add a scalar reward head.
- Implement pairwise loss manually.
- Unit-test sign, ordering, batch dimensions, and gradients.
- Track pairwise accuracy and reward margins.

### Experiment
- Start with 2,000 pairs or fewer.
- Compare a simple baseline and trained reward model.
- Inspect correctly and incorrectly ranked pairs, including length effects.

### Resources
- InstructGPT: https://arxiv.org/abs/2203.02155
- Anthropic HH-RLHF: https://huggingface.co/datasets/Anthropic/hh-rlhf
- Stanford MS&E 319: https://web.stanford.edu/class/msande319/

### Deliverables
Reward-model code, tests, checkpoint, ranking metrics, bias analysis, and report.

### Completion gate
You can derive the pairwise objective and explain what reward-model accuracy does—and does not—tell you.

---

## Week 04 — Reinforcement-Learning Foundations

**Goal:** understand the RL concepts used in language-model post-training without prematurely training an LLM with RL.

### Study
- Markov decision processes: states, actions, transitions, rewards.
- Policies, value functions, trajectories, episodic return, discount factor.
- Monte Carlo returns and reward-to-go.
- Policy gradients and REINFORCE.
- Baselines and variance reduction.
- Mapping token generation to sequential decisions.

### Derivations
- Calculate discounted returns for a short trajectory.
- Derive the REINFORCE estimator at an intuitive and mathematical level.
- Show how a baseline changes variance without changing the expected policy gradient under the usual state-dependent baseline condition.
- Relate a generated token, prefix state, and next-token action.

### Build
- Implement a tiny gridworld or use CartPole.
- Implement a tabular policy and REINFORCE.
- Add a baseline and compare learning curves.
- Test return calculation and log-probability gradients.

### Resources
- DeepLearning.AI Reinforcement Learning Specialization: https://www.deeplearning.ai/specializations/reinforcement-learning
- Spinning Up: https://spinningup.openai.com/en/latest/
- Sutton and Barto book: http://incompleteideas.net/book/the-book-2nd.html

### Deliverables
Working environment, REINFORCE implementation, plots, derivations, and report.

### Completion gate
You can explain the policy-gradient update and why sampled returns produce noisy gradients.

---

## Week 05 — Proximal Policy Optimisation (PPO)

**Goal:** understand the clipped policy update and its components in a small environment.

### Study
- Actor and critic.
- Old and current policy.
- Probability ratio and clipped surrogate objective.
- Advantage estimates and GAE.
- Value loss, entropy bonus, rollout batches, and multiple optimisation epochs.
- Instability, clipping fraction, and reward scaling.

### Derivations
- Derive the probability ratio from old and new action log probabilities.
- Work through a numerical example where the ratio is clipped.
- Calculate a short GAE example.
- Explain why PPO reuses rollout data only for a limited number of epochs.

### Build
- Implement PPO for CartPole or the Week 04 environment.
- Log policy loss, value loss, entropy, approximate KL, clip fraction, and episodic return.
- Unit-test ratio, clipping, advantage normalisation, and terminal handling.
- Compare with REINFORCE.

### Language-model connection
Map the actor to the language policy and generated tokens to actions. Explain the role of reference/old policies and KL constraints in RLHF. Do not require a costly full LLM PPO run this week.

### Resources
- PPO paper: https://arxiv.org/abs/1707.06347
- Spinning Up PPO: https://spinningup.openai.com/en/latest/algorithms/ppo.html
- DeepLearning.AI RL: https://www.deeplearning.ai/specializations/reinforcement-learning

### Deliverables
Tested PPO implementation, learning curves, diagnostics, and a short note connecting PPO to language-model RL.

### Completion gate
You can explain every PPO loss term and diagnose a run using its metrics.

---

## Week 06 — Direct Preference Optimisation (DPO)

**Goal:** train a policy directly from preference pairs and understand its relationship to KL-regularised RL.

### Study
- Reference policy and trainable policy.
- Chosen/rejected sequence log probabilities.
- Preference odds and the DPO objective.
- Beta and the strength of preference optimisation.
- Completion masking and length considerations.
- DPO versus reward-model-plus-RL pipelines.

### Derivations
- Start from the KL-regularised reward-maximisation setup.
- Explain the optimal-policy relationship used to derive DPO.
- Derive the log-sigmoid preference objective.
- Work a numerical example with policy/reference log-probability differences.
- Explain beta's qualitative effect.

### Build
- Use the Week 01 SFT checkpoint as policy initialisation.
- Calculate sequence log probabilities manually.
- Implement the DPO loss in plain PyTorch.
- Unit-test chosen/rejected ordering, masks, reference gradients, and beta.
- Compare manual loss with TRL on a tiny batch.

### Experiment
- Use a small UltraFeedback Binarized subset.
- Compare beta 0.05, 0.1, 0.2, and 0.5.
- Keep a fixed preference and capability evaluation set.
- Optional 1.5B scale-up only after the 0.5B run is stable.

### Resources
- DPO paper: https://arxiv.org/abs/2305.18290
- Stanford MS&E 319: https://web.stanford.edu/class/msande319/
- DPO course materials: https://dpo-course.github.io/

### Deliverables
Manual DPO loss, tests, adapter/checkpoint, beta comparison, and report.

### Completion gate
You can calculate the policy and reference sequence log probabilities and explain each term in the DPO objective.

---

## Week 07 — GRPO, RLVR, and Training Through Agent Harnesses

**Goal:** learn to update a language policy from its own sampled outputs and from interaction with an external task environment.

This week contains two related but distinct settings:
1. **Single-turn verifiable tasks:** generate several answers to a prompt and score them with a deterministic verifier.
2. **Multi-step interactive tasks:** generate actions, let a harness execute them in an environment, collect observations, and score complete trajectories.

The focus is how the model is trained through these systems. Agent architecture and general agent-building belong in the separate AI Agents course.

### Study: GRPO and RLVR
- Group sampling, group-relative advantages, reward normalisation.
- Policy ratios and clipping.
- Verifiable rewards versus learned/model-judged rewards.
- Reward sparsity, identical-reward groups, and verifier reliability.
- Compare GRPO with PPO and REINFORCE.
- Read DeepSeekMath, DeepSeek-R1, and Dr. GRPO.

### Study: harness-based training
Understand the responsibilities and boundaries of:
- Policy/model: selects the next action or token.
- Harness: formats observations, exposes action interfaces, executes actions, and logs events.
- Environment: owns task state and returns observations/results.
- Reward/verifier: judges outcomes independently of the model's claims.
- Trainer: turns rollouts and learning signals into parameter updates.
- Evaluator: measures generalisation on held-out tasks.

Learn episode reset/termination, tool errors, timeouts, invalid actions, partial trajectories, rollout freshness, on-policy versus offline data, and safe execution boundaries.

### Derivations
- Calculate group mean, standard deviation, and relative advantages for a small group.
- Handle the all-equal-reward case explicitly.
- Work a clipped policy-ratio example.
- Explain how an episode-level outcome reward can be associated with generated actions.
- Distinguish token-level policy actions from environment observations and tool outputs.

### Build from scratch
1. Implement a tiny deterministic text environment with a small state/action space and objectively checkable goals.
2. Define a minimal harness contract: reset, present observation, accept action, execute, return result, terminate.
3. Implement a trajectory schema recording episode ID, step, observation, action, tool result, reward, terminal flag, and metadata.
4. Write a trajectory logger and inspect complete episodes.
5. Implement a deterministic verifier independent of model text.
6. Collect scripted/expert demonstrations and convert them to SFT examples.
7. Train a small policy on demonstrations (behavioural cloning/SFT).
8. Sample trajectories from the policy and score task outcomes.
9. Implement a simple policy-gradient update, then compare with PPO or GRPO where feasible.

### Model and task experiments
- Single-turn RLVR: Qwen2.5-0.5B-Instruct with synthetic arithmetic prompts first.
- Add a small DeepMath-103K sample only after the verifier and baseline are working.
- Interactive setting: start with a tiny deterministic environment, not a full browser/computer-use benchmark.
- Use SmolLM2-135M for pipeline debugging; use Qwen2.5-0.5B for the main model experiment.
- 1.5B is an optional scale-up, not a requirement.

### Evaluation
- Exact-match/task success rate on held-out tasks.
- Valid action/tool-call rate.
- Invalid action and tool-error rates.
- Number of steps and tokens to completion.
- Recovery after a failed action.
- Generalisation to held-out environment variations.
- Reward hacking checks: cases where the score is high but the task was not actually completed.
- Compare base/instruction policy, SFT on demonstrations, and RL-updated policy.

### Resources
- Stanford CS336: https://cs336.stanford.edu/
- DeepSeekMath / GRPO: https://arxiv.org/abs/2402.03300
- DeepSeek-R1: https://arxiv.org/abs/2501.12948
- Dr. GRPO: https://arxiv.org/abs/2503.20783
- Yale post-training schedule: https://nlp.cs.yale.edu/cpsc4880/schedule/

### Deliverables
- Minimal harness/environment interface.
- Trajectory schema, logger, and sample episodes.
- Deterministic verifier and reward function.
- SFT-from-demonstrations experiment.
- Interactive policy-optimisation experiment.
- Held-out evaluation and reward-hacking analysis.

### Completion gate
You can trace the complete path from observation to action, environment feedback, trajectory, reward, and model update—and explain which component is responsible for each step.

---

## Week 08 — Reward Design, Verifiers, and Evaluation

**Goal:** understand how reward definitions shape behaviour and how to detect when an apparently improving model is exploiting the metric.

### Study
- Outcome rewards, process rewards, rubric rewards, and learned reward models.
- Deterministic verifiers and LLM-as-judge.
- Reward composition, scaling, sparsity, and conflicting objectives.
- Specification gaming and reward hacking.
- Evaluation design, contamination, and judge reliability.

### Build
- Create correctness and format reward components for a narrow task.
- Combine them and inspect trade-offs.
- Construct examples that exploit naive reward functions.
- Compare model-judged and deterministic outcomes.
- Build an evaluation script that reports metrics and representative examples.

### Evaluation
- Correlation between reward and true task success.
- False positives and false negatives.
- Sensitivity to reward weights.
- Held-out tasks and adversarial cases.

### Resources
- DeepLearning.AI evaluation course: https://www.deeplearning.ai/courses/evaluating-ai-agents/
- Yale CPSC 4880/5880: https://nlp.cs.yale.edu/cpsc4880/schedule/
- Constitutional AI: https://arxiv.org/abs/2212.08073

### Deliverables
Reward specification, verifier tests, exploit set, metric report, and analysis.

### Completion gate
You can explain why optimising a proxy reward can reduce real task performance and demonstrate at least one exploit.

---

## Week 09 — Knowledge Distillation

**Goal:** transfer useful behaviour from a teacher to a smaller student and measure what is retained or lost.

### Study
- Teacher/student setup.
- Hard-label and soft-label distillation.
- Temperature-scaled distributions and KL divergence.
- Token-level versus sequence-level distillation.
- On-policy versus off-policy generation.
- Tokenizer compatibility and limitations.

### Derivation
For teacher distribution p_T and student distribution p_S:
L_KD = T² D_KL(p_T^T || p_S^T).
Explain temperature scaling, the T² factor, and the direction of KL. Work a small probability example.

### Build
- Teacher: SmolLM2-360M; student: SmolLM2-135M.
- Generate or select about 500 checked teacher demonstrations.
- Implement sequence-level distillation using hard targets.
- If teacher/student tokenizers are compatible, add a soft-logit experiment; otherwise explain why direct token-level KL is invalid.
- Compare student before and after distillation.

### Evaluation
- Task success/quality on held-out prompts.
- Teacher/student gap.
- Output length, format, and failure categories.
- Cost and runtime are recorded, not optimised as a separate quantization project.

### Resources
- GKD: https://arxiv.org/abs/2306.13649
- MiniLLM: https://arxiv.org/abs/2306.08543
- Stanford MS&E 319: https://web.stanford.edu/class/msande319/

### Deliverables
Teacher data, student checkpoint/adapter, distillation implementation, evaluation, and report.

### Completion gate
You can explain the difference between hard-target SFT and soft-target distillation, including tokenizer constraints.

---

## Week 10 — Research Reproduction

**Goal:** reproduce one paper's central idea at a clearly declared scale and scope.

### Choose one
- DeepSeek-R1 / GRPO: https://arxiv.org/abs/2501.12948
- Dr. GRPO: https://arxiv.org/abs/2503.20783
- GKD: https://arxiv.org/abs/2306.13649
- MiniLLM: https://arxiv.org/abs/2306.08543
- GSPO: https://arxiv.org/abs/2507.18071

### Workflow
1. Read the paper and identify the exact claim being tested.
2. Extract the algorithm and derive its central equations.
3. Identify the smallest faithful experiment.
4. Implement the central component and test it independently.
5. Define baseline, dataset, metrics, and expected outcome before running.
6. Run a controlled experiment and record deviations from the paper.
7. Analyse failures and limitations.

### Deliverables
Paper summary, equation notes, implementation, experiment config, result table, and reproduction report.

### Completion gate
You can distinguish what you reproduced from what you simplified, omitted, or could not validate.

---

## Week 11 — Compare Custom Implementations with Hugging Face TRL

**Goal:** connect transparent implementations to maintained training infrastructure.

### Study and implement
- SFTTrainer
- RewardTrainer
- DPOTrainer
- PPO components where supported by the pinned version
- GRPOTrainer

TRL APIs evolve. Pin a version, record it, and consult documentation for that exact version.

### Compare
- Data formatting and chat templates.
- Loss computation and masking.
- Reference-policy handling.
- Generation/rollout collection.
- Gradient accumulation and checkpointing.
- Logging, evaluation, and saved artifacts.
- What the trainer abstracts away.

### Deliverables
A comparison table linking each custom implementation to the relevant TRL API, plus one reproducible run and a versioned environment file.

### Resources
- TRL docs: https://huggingface.co/docs/trl/index
- Accelerate docs: https://huggingface.co/docs/accelerate/index

### Completion gate
You can explain the trainer's data and optimisation path rather than treating the API as a black box.

---

## Week 12 — Final Engineering Project

**Goal:** assemble a small, reproducible post-training laboratory.

### Required components
- Dataset preparation and split validation.
- SFT training.
- Manual LoRA implementation and adapter training.
- Reward-model training.
- REINFORCE and PPO reference implementations.
- DPO loss and experiment.
- GRPO/RLVR experiment.
- Interactive harness/environment rollout pipeline.
- Reward/verifier evaluation and reward-hacking tests.
- Knowledge-distillation experiment.
- One research reproduction.
- TRL comparison.
- Configs, tests, logs, checkpoints/adapters, and reports.

### Engineering requirements
- Clear separation of data, model, objective, trainer, evaluator, and environment.
- Reproducible configs and random seeds.
- Small smoke tests before GPU runs.
- Checkpoint/resume support.
- No test-set tuning.
- Resource usage documented.
- Limitations and failed experiments preserved.

### Final report
1. Problem and scope.
2. Methods and equations.
3. Dataset and model details.
4. Experimental design and baselines.
5. Results with uncertainty/limitations.
6. Failure analysis and reward-hacking checks.
7. Reproduction instructions.
8. What did not work and what should be tried next.

### Final completion gate
A new reader can reproduce the core experiments, run the tests, understand the training objectives, and inspect evidence for every major claim.
