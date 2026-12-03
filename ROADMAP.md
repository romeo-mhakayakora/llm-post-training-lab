# 20-Week LLM Post-Training Roadmap

This roadmap is exclusively about **updating and evaluating pretrained language models**. Reinforcement learning is taught through language-model policies: a prompt is the conditioning context, generated tokens form an action sequence, token log probabilities define the policy likelihood, and a response/task score supplies the learning signal.

There are no standalone CartPole, gridworld, or generic RL projects. There is no general agent-building module. Any verifier or task interface exists only to produce training/evaluation signals for a language model.

A week is complete when the learner can explain the method, derive its central objective, pass implementation tests, run a controlled experiment, and interpret the results. Plan for roughly 10–15 focused hours weekly; some RL weeks may need more.

## Operating constraints

- Laptop: reading, derivations, dataset inspection, preprocessing, CPU tests, tiny tensor-level implementations, and analysis.
- Colab: GPU fine-tuning, generation-heavy data creation, reward-model experiments, and LLM policy optimisation.
- Inspect actual GPU/VRAM before every training run. Do not assume a fixed Colab GPU.
- Begin with 135M–500M models, short sequences, small microbatches, and modest data subsets.
- Use gradient accumulation and LoRA/QLoRA where appropriate; checkpoint and test resume.
- Record versions, seeds, exact model revisions, tokenizer and chat template.
- Do not include inference optimisation or quantization as course modules.

## Suggested model ladder

| Role | Candidate |
|---|---|
| Loss/debugging | SmolLM2-135M |
| Small SFT and distillation | SmolLM2-360M |
| Main base checkpoint | Qwen2.5-0.5B Base |
| Preference/RL policy | A compatible instruction-tuned checkpoint from the same family or a documented SFT checkpoint |
| Selected scale-up | Qwen2.5-1.5B |

Check current model cards, licences, tokenizer/chat-template compatibility, and architecture support. Use one starting policy for a controlled comparison. Do not compare results from different starting models and attribute the difference to the training algorithm.

## Dataset and evaluation policy

Use small, documented teaching subsets—not benchmark-sized claims. Inspect dataset cards and licences before downloading. Keep prompt-level train/validation/test splits stable across methods, deduplicate before splitting where appropriate, and prevent near-duplicate leakage.

Candidate data:
- SFT: a carefully inspected instruction dataset such as Capybara or another small, licensed instruction corpus. Manually inspect examples; filter malformed, duplicated, low-quality, and overlong records.
- Preferences: UltraFeedback Binarized or another documented preference-pair dataset. Inspect pair construction, annotator/judge provenance, chosen/rejected quality, and possible label noise.
- Reward modelling: a subset of human preference data, with explicit caveats about domain, age, and annotation biases. Do not treat HH-RLHF as noise-free or universally representative.
- RLVR: synthetic arithmetic/reasoning prompts with deterministic answer checking. Label difficulty tiers and validate generators/verifiers independently before training.
- Evaluation: create a fixed, held-out prompt set for instruction adherence, correctness, formatting, and task-specific behaviour. Use small, clearly labelled subsets of established evaluations only after checking their licences and evaluation protocols. A small subset is a teaching instrument, not a leaderboard result.

For arithmetic RLVR, calibrate difficulty before optimisation:
1. Build easy, medium, and hard tiers with distinct skills.
2. Run the base/instruction policy before training.
3. Estimate pass rate and inspect errors per tier.
4. Remove trivial items and items that are unsolvable/ambiguous under the verifier.
5. Freeze a held-out set before reward tuning.
6. Report exact counts and confidence intervals.

## Week 00 — Foundations of LLM post-training

**Goal:** understand the language-model objects and computations that every post-training method manipulates.

### Study
- Pretraining versus post-training; base, instruction, and preference-aligned checkpoints.
- Tokenisation, special tokens, chat templates, causal attention, logits, labels, and shifted next-token targets.
- Conditional sequence probability: the probability of a completion given a prompt.
- Token log probabilities and sequence log probability; sum versus mean reduction.
- Teacher forcing, padding/attention masks, response masks, and truncation.
- Training loop: forward pass, loss, backward pass, optimiser, scheduler, checkpoint.
- Difference between training loss, reward, preference accuracy, and task evaluation.

### Derive and practise
- Trace a prompt/completion through tokenisation and causal next-token labels.
- Derive sequence log probability as the sum of token log probabilities conditioned on preceding tokens.
- Calculate a small cross-entropy and sequence log probability by hand.
- Explain why prompt tokens and padding tokens must be masked appropriately for response-only objectives.
- Explain how changing the tokenizer or chat template can invalidate a controlled comparison.

### Build
- Python environment and notebook kernel.
- Tokenisation/template inspection notebook.
- Tiny tensor-level causal-LM loss and sequence-log-probability functions.
- Unit tests for causal shifting, padding, response masks, and sequence reduction.

### Deliverables and gate
A concise post-training glossary, inspected tokenised examples, tested loss/log-probability functions, and an explanation of one model training step.

---

## Week 01 — Data curation and evaluation foundations

**Goal:** establish reliable training data and a baseline before changing model weights.

### Study
- Dataset schemas, provenance, licensing, deduplication, filtering, and contamination.
- Prompt/completion construction and chat-template consistency.
- Train/validation/test split design; group or prompt-level splitting.
- Data quality: correctness, relevance, diversity, formatting, verbosity, and ambiguity.
- Evaluation design: fixed prompts, rubrics, deterministic checks, human review, and judge-model limitations.
- Basic statistical reasoning: sample size, paired observations, variance, confidence intervals, and why tiny score differences can be noise.

### Build
- Dataset inspector: schema, missing fields, duplicates, token lengths, and sample viewer.
- Filtering pipeline with logged removal reasons.
- Stable split generator with a saved seed and split manifest.
- Baseline evaluation script that stores prompt, completion, model revision, generation settings, and score.
- A simple bootstrap confidence interval for an accuracy/proportion metric.

### Experiment
Evaluate the untouched starting model on a small fixed set. Record task-level and rubric-level results. Inspect a sample of successes and failures before training.

### Gate
You can explain where every training/evaluation example came from, reproduce the splits, and distinguish a measured score from evidence of a reliable improvement.

---

## Week 02 — Supervised fine-tuning (SFT)

**Goal:** adapt a base language model using supervised demonstrations.

### Study
- Instruction tuning and supervised demonstrations.
- Teacher forcing and causal next-token prediction.
- Full-sequence versus completion-only loss.
- Chat templates, role markers, truncation, padding, and label masking.
- Optimisation basics: learning rate, warm-up, weight decay, batch size, gradient accumulation, and overfitting.

### Derive
- Causal-LM cross-entropy from next-token likelihood.
- Why logits at position t predict token t+1.
- Completion-only loss and its masking equation.
- Effective batch size from microbatch and gradient accumulation.

### Build
- Prepare and inspect a small instruction dataset.
- Tokenise with the model's chat template.
- Print decoded input/label batches to verify masks.
- Implement a minimal PyTorch SFT loop with validation, checkpointing, and resume.
- Add tests for label alignment, ignored prompt/padding tokens, and loss calculation.

### Experiment
Fine-tune a small base model. Compare it with the untouched baseline on the frozen evaluation prompts. Inspect adherence, correctness, formatting, verbosity, and regressions.

### Gate
Reproduce the run and explain every tensor involved in the SFT loss.

---

## Week 03 — SFT data strategies and reasoning traces

**Goal:** understand that SFT quality depends on target construction and data quality, not only optimiser choice.

### Study
- Demonstration selection and quality filtering.
- Synthetic instruction generation and teacher-generated data quality checks.
- Reasoning-trace supervision: what is supervised, what can be verified, and why plausible-looking traces may be wrong.
- Format constraints and structured outputs.
- Data mixture, duplication, length distribution, and capability imbalance.
- Catastrophic forgetting and narrow-task overfitting.

### Build and experiment
- Create two filtered variants of the same small SFT corpus.
- Compare short-answer, explanation, and structured-format examples where appropriate.
- Add a reasoning dataset only when answers and a sample of traces can be independently checked.
- Compare data variants with identical model, split, training budget, and evaluation.
- Analyse per-category performance and examples, not just aggregate loss.

### Gate
Explain which data changes caused observable behavioural changes and which conclusions remain uncertain.

---

## Week 04 — LoRA and parameter-efficient fine-tuning

**Goal:** understand low-rank adaptation mathematically and implement it.

### Study and derive
For a frozen weight matrix W, define the update:
- W' = W + (alpha/r) BA
- A has shape (r, in_features)
- B has shape (out_features, r)
- Trainable parameters = r(in_features + out_features)

Derive parameter counts and compare with a full matrix update. Study rank, scaling, initialisation, target modules, adapter dropout, and adapter composition. Understand QLoRA conceptually as quantised frozen base weights with trainable adapters; quantization itself is not a separate course topic here.

### Build
- Implement LoRALinear in PyTorch.
- Test output shape, zero-adapter equivalence, frozen base weights, trainable adapter gradients, and parameter counts.
- Compare the manual layer with PEFT.
- Fine-tune the Week 02 task using selected ranks.

### Gate
Explain the dimensions and gradient flow and compare trainable parameter count, memory, runtime, and evaluation quality.

---

## Week 05 — Preference data and reward modelling

**Goal:** learn how preference comparisons can train a scalar reward model.

### Study
- Chosen/rejected completion pairs and preference collection.
- Bradley–Terry model: P(chosen > rejected) = sigmoid(r_chosen - r_rejected).
- Pairwise ranking loss.
- Reward margins, pairwise accuracy, calibration limits, and reward-model generalisation.
- Length, position, style, and annotator biases.
- Reward-model score is not an objective measure of truth or quality.

### Derive
Derive the pairwise negative log-likelihood and calculate losses for several reward differences. Explain why adding a constant to all reward values does not change pairwise preferences.

### Build
- Inspect and filter a small preference dataset.
- Tokenise chosen/rejected pairs consistently.
- Add a scalar reward head to a pretrained language-model encoder/backbone.
- Implement pairwise loss manually and test sign, dimensions, and gradients.
- Evaluate pairwise accuracy, reward margins, and subgroup behaviour.

### Gate
Explain the data assumptions and demonstrate that the reward model ranks held-out preference pairs better than chance without claiming universal quality judgement.

---

## Week 06 — KL-regularised RL for language models

**Goal:** derive the objective that connects reward maximisation, a reference policy, and preference optimisation.

### Study
- Language model as a conditional stochastic policy pi(y|x).
- Completion y as a token sequence; log pi(y|x) as the sum of response-token log probabilities.
- Expected reward over prompts and sampled completions.
- KL regularisation relative to a reference policy.
- Constrained optimisation and the Lagrangian view.
- Reward scale, KL coefficient/beta, and the quality-divergence trade-off.

### Derive
Work through the KL-regularised objective:
E[r(x,y)] - beta KL(pi(.|x) || pi_ref(.|x)).
Derive the corresponding optimal-policy relationship in the idealised setting and identify the assumptions. Connect the reward-plus-reference relationship to the DPO derivation in Week 09. Distinguish sequence-level KL from token-level approximations used in practical implementations.

### Build
- Calculate token and sequence log probabilities for toy completions.
- Implement a sampled KL estimator on synthetic logits.
- Plot how changing beta changes the reward/KL trade-off in a toy distribution.
- Unit-test reference-policy identity and sign conventions.

### Gate
Explain why unconstrained reward maximisation can move the policy into undesirable regions and why a reference policy is used.

---

## Week 07 — REINFORCE and policy gradients for language models

**Goal:** implement the score-function policy-gradient estimator using generated language-model completions.

### Study
- Expected reward objective over prompts and generated token sequences.
- Likelihood-ratio/score-function identity.
- Sequence-level reward and credit assignment to sampled response tokens.
- Baselines and variance reduction.
- On-policy samples and why policy changes alter the rollout distribution.
- Difference between reward, return, value, and advantage in a language-generation setting.

### Derive
For sampled completion y, derive the estimator based on:
R(x,y) * grad_theta log pi_theta(y|x).
Expand sequence log probability into the sum over generated response tokens. Derive the effect of subtracting a baseline that does not depend on the sampled action.

### Build
- Use a tiny causal LM or synthetic token policy to test the gradient estimator.
- Generate multiple completions for a small set of prompts.
- Implement a simple scalar/verifiable reward for a narrow text task.
- Compute response-only log probabilities and a REINFORCE loss.
- Compare no baseline with a batch/group baseline on identical prompts.
- Test gradient flow and mask correctness before attempting model updates.

### Gate
Show that the update is applied to language-model parameters and explain how sampled completions provide the learning signal. No CartPole or generic environment is used.

---

## Week 08 — PPO for LLM post-training

**Goal:** understand PPO as used to update a language-model policy from generated completions.

### Study
- Old and current policy log probabilities for sampled response tokens.
- Importance ratios at token positions.
- Clipped surrogate objective and advantages.
- Value/critic model and generalised advantage estimation where applicable.
- Reference policy and KL control in RLHF-style training.
- Entropy, value loss, policy loss, rollout batches, and multiple optimisation epochs.
- Practical differences between textbook PPO and LLM PPO implementations.

### Derive and calculate
- Token-level probability ratio from old/new log probabilities.
- Clipped objective for positive and negative advantages.
- A short GAE calculation.
- How response masks affect policy and value losses.
- Distinguish PPO clipping from gradient clipping.
- Explain why the reference-policy KL penalty is conceptually different from the old-policy ratio.

### Build
- Implement a minimal PPO objective on synthetic token log probabilities.
- Test clipping, masks, advantage signs, and KL calculations.
- Trace a rollout batch from prompt sampling to response generation, scoring, old log-prob storage, and optimisation.
- Inspect a maintained LLM post-training implementation and map its tensors to the equations.
- Run a small Colab experiment only if the model/runtime budget allows; otherwise complete a tested loss-level implementation and analyse a documented trainer run.

### Gate
Explain every term in the LLM PPO objective and identify which quantities are fixed during an optimisation epoch.

---

## Week 09 — Direct Preference Optimisation (DPO)

**Goal:** derive DPO from KL-regularised preference optimisation and implement it.

### Study and derive
- Policy and reference model.
- Chosen/rejected sequence log probabilities.
- Optimal-policy relationship from Week 06.
- Bradley–Terry preference model and substitution of the implicit reward.
- DPO objective and beta sensitivity.
- Response-only masking, sequence sum reduction, and length effects.

Derive the DPO loss step by step. State assumptions and explain why DPO avoids separately training a reward model and running an online RL loop in its basic form.

### Build
- Implement response-only sequence log probability with causal shifting.
- Implement DPO loss in PyTorch.
- Test synthetic examples where chosen/rejected likelihoods reverse.
- Fine-tune from a documented SFT checkpoint with a fixed reference model.
- Evaluate on held-out preference pairs and the fixed prompt suite.

### Gate
Derive and test DPO without relying on a trainer's opaque loss implementation.

---

## Week 10 — DPO-family methods: IPO, KTO, and SimPO

**Goal:** understand how preference-optimisation methods change the objective or assumptions.

### Study
- IPO motivation and its treatment of preference overfitting/regularisation.
- KTO's use of desirable/undesirable feedback and prospect-theoretic framing.
- SimPO's reference-free formulation and length-normalised sequence scoring.
- What each method assumes about preference data and reference models.
- Why reported improvements are sensitive to model, dataset, prompt, and evaluation setup.

### Build
- Implement simplified loss functions from the original papers or maintained reference implementations.
- Unit-test dimensions, signs, and reduction conventions.
- Run loss-level comparisons on identical toy batches.
- If compute permits, compare one selected variant with DPO on the same small dataset and starting checkpoint.

### Gate
Explain the mathematical difference among the methods and avoid treating them as interchangeable recipes.

---

## Week 11 — Reward design and reward-model evaluation

**Goal:** establish whether the learning signal measures the behaviour the experiment intends to improve.

### Study
- Verifiable rewards, learned reward models, rubric-based rewards, and LLM-as-a-judge.
- Reward hacking and specification gaming.
- Reward composition, scaling, and conflicting objectives.
- Judge reliability, position bias, verbosity bias, and prompt sensitivity.
- Independent correctness labels and human spot checks.
- Reward over-optimisation and distribution shift.

### Build
- Write a reward specification before implementing the reward.
- Create adversarial and edge-case examples.
- Compare reward scores against independent correctness or preference labels.
- Measure false positives and false negatives.
- Evaluate on held-out prompts and paraphrases.
- Record reward distributions before and after optimisation.

### Gate
Demonstrate at least one way the reward can be gamed and explain how the evaluation detects it.

---

## Week 12 — Reinforcement learning with verifiable rewards (RLVR)

**Goal:** use objective answer checking to train or analyse a language model.

### Study
- Verifiable outcome rewards and their limits.
- Exact-match, normalised numeric, symbolic, and structured validators.
- Answer extraction versus reasoning-trace verification.
- Sparse outcome rewards and reward sparsity.
- Prompt difficulty, pass@k intuition, and base-policy capability.
- Why a correct final answer does not prove every intermediate reasoning step is valid.

### Build
- Generate a small synthetic arithmetic dataset with answer keys and difficulty labels.
- Unit-test the verifier against correct, incorrect, malformed, equivalent-format, and adversarial answers.
- Evaluate the base model before training.
- Freeze train/validation/test prompt splits.
- Generate multiple completions per prompt and calculate outcome rewards.
- Run a small policy-gradient/RLVR experiment only after verifier tests pass.

### Gate
Show that the verifier is correct on a manually inspected test suite and report task accuracy separately from format validity.

---

## Week 13 — Group Relative Policy Optimisation (GRPO)

**Goal:** understand and implement group-relative policy optimisation for LLM completions.

### Study
- Multiple sampled completions per prompt.
- Group reward mean and standard deviation.
- Relative advantage construction.
- Policy ratios, clipping, reference-policy regularisation, and response masks.
- PPO versus GRPO and the role of a learned critic.
- Degenerate groups with identical rewards and numerical handling.
- Length bias and normalisation choices.

### Derive and build
- Calculate group-relative advantages by hand.
- Implement the advantage calculation and test zero-variance groups.
- Implement a simplified GRPO loss using synthetic token log probabilities.
- Verify response masks and sequence/token reductions.
- Compare group sizes and reward distributions on the fixed arithmetic tasks.
- Inspect the current TRL implementation and compare each component with the paper.

### Research questions
- How does group size affect reward variance and compute?
- What happens when the policy solves nearly every prompt or almost none?
- How can response length or reward normalisation bias the update?
- What problems do Dr. GRPO and GSPO attempt to address? Read their objective definitions and identify which bias/instability each targets; do not treat these variants as mandatory production recipes.

### Gate
Produce a tested GRPO loss and explain the complete path from prompt to sampled completions, rewards, advantages, and model update.

---

## Week 14 — Rollout generation and post-training systems

**Goal:** understand the data-generation and bookkeeping problems that arise when training language models from sampled completions.

### Study
- Rollout sampling, temperature, top-p, stopping, and truncation.
- Prompt batching and generation throughput.
- Policy versioning and rollout freshness.
- On-policy versus off-policy samples and policy staleness.
- Old-policy log-probabilities and importance ratios.
- Sequence-level versus token-level objectives and reduction choices.
- Padding, packed sequences, response masks, and variable-length completions.
- Why high-throughput generation systems are used in larger post-training runs.

### Build
- Define a rollout record schema: prompt, completion tokens, model revision, generation config, old log probabilities where required, reward, termination reason, and timestamp/step.
- Validate round-trip storage and exact model/config provenance.
- Simulate stale versus fresh rollout batches with synthetic log probabilities.
- Compare sum/mean sequence scoring and token-level loss on completions of different lengths.
- Read about high-throughput generation systems such as vLLM as training infrastructure; running a production rollout cluster is not required.

### Gate
Explain how incorrect rollout bookkeeping can invalidate a policy update even if the loss code is mathematically correct.

---

## Week 15 — Rejection sampling and iterative SFT

**Goal:** improve a model by sampling candidate completions, selecting high-quality outputs, and training on them.

### Study
- Best-of-N sampling and selection.
- Rejection sampling with verifiers or preference/reward models.
- Selection bias and distribution changes.
- Iterated SFT and self-training.
- Why repeated filtering can narrow diversity or amplify reward-model errors.
- Difference between supervised selection and online policy optimisation.

### Build
- Generate several candidate completions per prompt.
- Rank/filter using a deterministic verifier or carefully audited rubric.
- Inspect selected and rejected examples.
- Create a new SFT dataset with provenance.
- Fine-tune and compare with the previous checkpoint on held-out prompts.
- Track diversity and failure modes, not only selected-sample quality.

### Gate
Show whether selected data improves held-out behaviour and discuss selection bias.

---

## Week 16 — Knowledge distillation

**Goal:** transfer useful behaviour from a stronger teacher to a smaller student.

### Study
- Teacher-generated demonstrations and response filtering.
- Hard-target SFT versus soft-target distillation.
- Logit matching and temperature.
- Teacher/student capacity gap.
- Data coverage, teacher errors, and imitation limits.

### Build
- Generate a small teacher dataset and quality-check it.
- Train a small student on teacher completions.
- If compatible logits are available, compare hard-target and soft-target losses on a tiny example.
- Evaluate teacher and student on the same held-out set.
- Record where the student imitates errors or loses capabilities.

### Gate
Explain what knowledge is transferred by each distillation objective and what the experiment cannot establish.

---

## Week 17 — Evaluation and statistical analysis

**Goal:** make defensible claims about post-training changes.

### Study
- Paired evaluation and why prompts should be shared across checkpoints.
- Bootstrap confidence intervals for paired score differences.
- Multiple random seeds and run-to-run variance.
- McNemar-style paired binary comparisons where appropriate.
- Multiple comparisons and selective reporting.
- Human evaluation protocol, blinding, rubric consistency, and judge-model caveats.
- Benchmark contamination and benchmark overfitting.

### Build
- Create a paired evaluation table.
- Bootstrap confidence intervals for score differences.
- Compare at least two seeds for one affordable experiment.
- Perform error categorisation and representative example analysis.
- Write a results section that separates observed results, uncertainty, and interpretation.

### Gate
Do not call a small noisy score change an improvement without discussing uncertainty and evaluation limitations.

---

## Week 18 — Research reproduction

**Goal:** reproduce one central result or algorithmic claim from a post-training paper at a scale that is honest about compute.

### Process
1. Select a paper with an objective that can be tested on a small model.
2. Extract the exact claim, assumptions, model, data, and evaluation.
3. Identify which details are missing or impossible to reproduce.
4. Implement the central objective independently.
5. Run a small controlled experiment with baselines.
6. Compare the direction and limitations of the result with the paper.
7. Preserve failed runs and deviations.

### Gate
Produce a reproduction report that distinguishes exact replication, partial reproduction, and conceptual reimplementation.

---

## Week 19 — Final project

**Goal:** complete an end-to-end, reproducible LLM post-training investigation.

Choose one focused question, for example:
- Does higher-quality SFT data outperform a larger quantity of weaker demonstrations?
- How do DPO beta and response-length reduction affect preference optimisation?
- Does GRPO improve a calibrated arithmetic task beyond rejection sampling?
- Does iterative SFT improve a narrow task or amplify errors?
- What is the capability/quality trade-off when distilling a teacher into a smaller student?

### Required artefacts
- Research question and hypothesis.
- Data card, licences, filtering, and split manifest.
- Baseline checkpoint and evaluation results.
- Reproducible training code/configuration.
- Unit tests for the central objective and data masks.
- Checkpoints or adapters and training logs.
- Paired evaluation, uncertainty estimates, and failure analysis.
- Technical report with limitations and reproduction instructions.

### Final gate
Another person should be able to understand the method, inspect the code, reproduce the small-scale experiment, and see exactly what the evidence supports.

---

## Completion checklist

- [ ] Explain causal-LM training and token/sequence log probabilities.
- [ ] Curate a dataset and produce stable, leakage-aware splits.
- [ ] Implement SFT and completion-only masking.
- [ ] Implement LoRA and verify parameter/gradient behaviour.
- [ ] Train and evaluate a pairwise reward model.
- [ ] Derive KL-regularised policy optimisation.
- [ ] Implement LLM-specific REINFORCE and PPO loss components.
- [ ] Derive and implement DPO.
- [ ] Compare selected DPO-family objectives.
- [ ] Validate rewards and construct reward-hacking tests.
- [ ] Implement a verifier-based RLVR pipeline.
- [ ] Implement and test GRPO loss/advantages.
- [ ] Analyse rollout freshness, masks, and sequence/token reductions.
- [ ] Run rejection sampling/iterative SFT and distillation experiments.
- [ ] Report paired results and uncertainty.
- [ ] Complete a documented research reproduction and final project.
