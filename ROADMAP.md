# 12-Week LLM Post-Training Roadmap

This roadmap is exclusively about **updating and evaluating pretrained language models**. Reinforcement learning is taught through language-model policies: a prompt is the conditioning context, generated tokens form an action sequence, token log probabilities define the policy likelihood, and a response/task score supplies the learning signal.

There are no standalone CartPole, gridworld, or generic RL projects. There is no general agent-building module. Any verifier or task interface exists only to produce training/evaluation signals for a language model.

The schedule is **12 core weeks**. SFT is intentionally kept compact; the learner should understand and implement it, evaluate the result, and move on. Difficult topics—DPO derivation, PPO, RLVR/GRPO, and rollout mechanics—have optional deep dives that can take extra time. These are flexible extensions, not a requirement to make every module longer.

Plan around 8–12 focused hours per week on average. Some advanced weeks may need more. Progress is mastery-based: complete the derivation, tests, experiment, and report before moving on.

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
| Preference/RL policy | Compatible instruction-tuned or documented SFT checkpoint |
| Selected scale-up | Qwen2.5-1.5B |

Check current model cards, licences, tokenizer/chat-template compatibility, and architecture support. Use one starting policy for a controlled comparison. Do not compare results from different starting models and attribute the difference to the training algorithm.

## Dataset and evaluation policy

Use small, documented teaching subsets—not benchmark-sized claims. Inspect dataset cards and licences before downloading. Keep prompt-level train/validation/test splits stable across methods, deduplicate before splitting where appropriate, and prevent near-duplicate leakage.

Candidate data:
- SFT: a carefully inspected instruction dataset such as Capybara or another small, licensed instruction corpus. Manually inspect examples; filter malformed, duplicated, low-quality, and overlong records.
- Preferences: UltraFeedback Binarized or another documented preference-pair dataset. Inspect pair construction, annotator/judge provenance, chosen/rejected quality, and possible label noise.
- Reward modelling: a subset of human preference data, with explicit caveats about domain, age, and annotation biases. Do not treat HH-RLHF as noise-free or universally representative.
- RLVR: synthetic arithmetic/reasoning prompts with deterministic answer checking. Label difficulty tiers and validate generators/verifiers independently before training.
- Evaluation: create a fixed, held-out prompt set for instruction adherence, correctness, formatting, and task-specific behaviour. Consider carefully documented subsets of IFEval, GSM8K, or MMLU only when suitable; a small subset is a teaching diagnostic, not a broad benchmark claim.

For arithmetic RLVR, calibrate difficulty before optimisation:
1. Build easy, medium, and hard tiers with distinct skills.
2. Run the base/instruction policy before training.
3. Estimate pass rate and inspect errors per tier.
4. Remove trivial items and items that are unsolvable/ambiguous under the verifier.
5. Freeze a held-out set before reward tuning.
6. Report exact counts and uncertainty.

---

## Week 00 — Foundations and evaluation baseline

**Goal:** understand the language-model objects every post-training method manipulates, and establish a baseline before changing weights.

### Study
- Pretraining versus post-training; base, instruction, and preference-aligned checkpoints.
- Tokenisation, special tokens, chat templates, causal attention, logits, labels, and shifted next-token targets.
- Conditional sequence probability and token log probabilities.
- Sequence log probability as sum versus mean of response-token log probabilities.
- Teacher forcing, padding/attention masks, response masks, and truncation.
- Training loop: forward pass, loss, backward pass, optimiser, scheduler, checkpoint.
- Difference between training loss, reward, preference accuracy, and task evaluation.
- Basic evaluation: fixed prompts, deterministic checks, rubric-based review, paired comparisons, and small-sample uncertainty.

### Derive and practise
- Trace a prompt/completion through tokenisation and causal next-token labels.
- Derive sequence log probability as the sum of response-token log probabilities conditioned on preceding tokens.
- Calculate a small cross-entropy and sequence log probability by hand.
- Explain why prompt tokens and padding tokens must be masked appropriately.
- Explain how changing tokenizer/chat template can invalidate a comparison.

### Build
- Python environment and notebook kernel.
- Tokenisation/template inspection notebook.
- Tiny tensor-level causal-LM loss and sequence-log-probability functions.
- Unit tests for causal shifting, padding, response masks, and sequence reduction.
- Baseline evaluation script that saves prompts, outputs, model revision, generation settings, and scores.

### Deliverables and gate
A glossary, inspected tokenised examples, tested loss/log-probability functions, baseline outputs, and an explanation of one model training step.

---

## Week 01 — Data curation and supervised fine-tuning

**Goal:** prepare a clean instruction dataset and adapt a pretrained model using supervised demonstrations.

### Study
- Dataset schemas, provenance, licensing, deduplication, filtering, and contamination.
- Instruction/response construction and chat-template consistency.
- Prompt-level train/validation/test split design.
- Demonstration quality: correctness, relevance, diversity, formatting, ambiguity, and length.
- Teacher forcing and causal next-token prediction.
- Full-sequence versus completion-only loss.
- Learning rate, warm-up, weight decay, batch size, gradient accumulation, and overfitting.

### Derive
- Causal-LM cross-entropy from next-token likelihood.
- Why logits at position t predict token t+1.
- Completion-only loss and its response-mask equation.
- Effective batch size from microbatch and gradient accumulation.

### Build
- Inspect a small instruction dataset and document its source/licence.
- Filter malformed, duplicated, low-quality, and overlong records; log removal reasons.
- Create stable splits and inspect tokenised samples.
- Implement a minimal PyTorch SFT loop with validation, checkpointing, and resume.
- Test label alignment, ignored prompt/padding tokens, and loss calculation.
- Fine-tune a small model; compare it with the untouched baseline on the frozen prompt suite.

### Deliverables and gate
A data card, split manifest, tested SFT loop, checkpoint/adapter, and short evaluation report. You should be able to explain every tensor involved in the SFT loss. **Do not extend this week unnecessarily once those requirements are met.**

---

## Week 02 — LoRA and SFT data strategies

**Goal:** understand parameter-efficient adaptation and how demonstration construction affects model behaviour.

### Study and derive
For a frozen weight matrix W, define the low-rank update:
- W' = W + (alpha/r) BA
- A has shape (r, in_features)
- B has shape (out_features, r)
- Trainable parameters = r(in_features + out_features)

Derive parameter counts and compare with a full matrix update. Study rank, scaling, initialisation, target modules, adapter dropout, and adapter composition. Understand QLoRA conceptually as quantised frozen base weights with trainable adapters; quantization is not a separate course topic.

Also study:
- Demonstration selection, quality filtering, and synthetic instruction generation.
- Reasoning-trace supervision and how to check traces/answers.
- Data mixture, duplication, length distribution, and capability imbalance.
- Catastrophic forgetting and narrow-task overfitting.

### Build
- Implement LoRALinear in PyTorch.
- Test output shape, zero-adapter equivalence, frozen base weights, adapter gradients, and parameter counts.
- Compare the manual layer with PEFT.
- Compare two small, filtered SFT data variants using the same base checkpoint, budget, and evaluation.
- Inspect examples where loss improves but behaviour does not.

### Extension (optional)
Run a small LoRA rank/target-module ablation or compare completion-only and full-sequence training. Stop when you can explain the parameterisation and interpret one controlled comparison.

### Gate
Explain dimensions and gradient flow, and compare trainable parameter count, memory, runtime, and evaluation quality.

---

## Week 03 — Preference data and reward modelling

**Goal:** understand how pairwise preferences can train a scalar reward model.

### Study
- Chosen/rejected completion pairs and preference collection.
- Bradley–Terry model: P(chosen > rejected) = sigmoid(r_chosen - r_rejected).
- Pairwise ranking loss.
- Reward margins, pairwise accuracy, calibration limits, and reward-model generalisation.
- Length, position, style, and annotator biases.
- A reward-model score is not an objective measure of truth or quality.

### Derive
Derive pairwise negative log-likelihood and calculate losses for several reward differences. Explain why adding a constant to all reward values does not change pairwise preferences.

### Build
- Inspect and filter a small preference dataset.
- Tokenise chosen/rejected pairs consistently.
- Add a scalar reward head to a pretrained language-model backbone.
- Implement pairwise loss manually and test sign, dimensions, and gradients.
- Evaluate pairwise accuracy, reward margins, and subgroup behaviour.

### Deliverables and gate
A tested pairwise loss, reward-model checkpoint or loss-level implementation, and report on held-out pairs and known dataset limitations.

---

## Week 04 — KL-regularised policy optimisation and DPO derivation

**Goal:** derive the relationship between reward maximisation, a reference policy, and direct preference optimisation.

### Study
- Language model as a conditional stochastic policy pi(y|x).
- Completion y as a token sequence; log pi(y|x) is the sum of response-token log probabilities.
- Expected reward over prompts and sampled completions.
- KL regularisation relative to a reference policy.
- Constrained optimisation and the Lagrangian view.
- Reward scale, KL coefficient/beta, and the quality-divergence trade-off.
- Bradley–Terry preference model.

### Derive
Start from the KL-regularised objective for a prompt $x$:

$
\\mathbb{E}_{y\\sim\\pi(\\cdot\\mid x)}[r(x,y)]
-
\\beta D_{\\mathrm{KL}}\\!\\left(
\\pi(\\cdot\\mid x)\\,\\|\\,\\pi_{\\mathrm{ref}}(\\cdot\\mid x)
\\right)
$

Under the usual idealised assumptions, the optimal policy is:

$
\\boxed{
\\pi^*(y\\mid x)
=
\\frac{1}{Z(x)}\\pi_{\\mathrm{ref}}(y\\mid x)
\\exp\\!\\left(\\frac{r(x,y)}{\\beta}\\right)
}
$

Rearrange to obtain the implicit reward:

$
\\boxed{
r(x,y)
=
\\beta\\log\\frac{\\pi^*(y\\mid x)}{\\pi_{\\mathrm{ref}}(y\\mid x)}
+
\\beta\\log Z(x)
}
$

Apply the Bradley–Terry preference model:

$
P(y_w\\succ y_l\\mid x)
=
\\sigma\\!\\left(r(x,y_w)-r(x,y_l)\\right)
$

Because $Z(x)$ depends only on the prompt, its contribution cancels between the chosen completion $y_w$ and rejected completion $y_l$. The resulting preference probability is:

$
\\boxed{
P(y_w\\succ y_l\\mid x)
=
\\sigma\\!\\left(
\\beta\\left[
\\log\\frac{\\pi^*(y_w\\mid x)}{\\pi_{\\mathrm{ref}}(y_w\\mid x)}
-
\\log\\frac{\\pi^*(y_l\\mid x)}{\\pi_{\\mathrm{ref}}(y_l\\mid x)}
\\right]
\\right)
}
$

In the trainable objective, use the current policy $\\pi_\\theta$:

$
\\boxed{
\\mathcal{L}_{\\mathrm{DPO}}(\\theta)
=
-\\log\\sigma\\!\\left(
\\beta\\left[
\\log\\frac{\\pi_\\theta(y_w\\mid x)}{\\pi_{\\mathrm{ref}}(y_w\\mid x)}
-
\\log\\frac{\\pi_\\theta(y_l\\mid x)}{\\pi_{\\mathrm{ref}}(y_l\\mid x)}
\\right]
\\right)
}
$

State the idealised assumptions and limitations; do not memorise the final loss without understanding why the prompt-dependent normalising term cancels.

### Build
- Calculate token and sequence log probabilities for toy completions.
- Implement a sampled KL estimator on synthetic logits.
- Plot the reward/KL trade-off for a toy distribution.
- Unit-test reference-policy identity and sign conventions.

### Deep dive (recommended if needed)
Spend extra sessions on the derivation, the Bradley–Terry model, the role of beta, and the difference between sequence-level KL and practical token-level estimators.

### Gate
Derive the DPO objective from the KL-regularised formulation and explain why unconstrained reward maximisation can move a policy into undesirable regions.

---

## Week 05 — DPO implementation and preference-optimisation variants

**Goal:** implement DPO and understand what selected variants change.

### Study
- Policy and reference model; chosen/rejected sequence log probabilities.
- DPO objective and beta sensitivity.
- Response-only masking, sequence sum reduction, and length effects.
- IPO, KTO, and SimPO: differences in feedback assumptions, reference-model use, and objective construction.
- Preference-data noise and overfitting.

### Build
- Implement response-only sequence log probability with correct causal shifting.
- Implement DPO loss in PyTorch.
- Test synthetic examples where chosen/rejected likelihoods reverse.
- Fine-tune from a documented SFT checkpoint with a fixed reference model, using LoRA if suitable.
- Evaluate on held-out preference pairs and the fixed prompt suite.
- Read original IPO, KTO, and SimPO papers; implement at least one selected variant at loss level and compare its assumptions with DPO.

### Deep dive (optional)
Run a controlled DPO beta sweep or train one variant on the same starting checkpoint/data. Keep the baseline and evaluation protocol fixed.

### Gate
Derive and test DPO without relying on a trainer's opaque loss implementation, and explain how at least one variant differs mathematically.

---

## Week 06 — Policy gradients for language models

**Goal:** implement the score-function policy-gradient estimator using generated completions.

### Study
- Expected reward objective over prompts and generated token sequences.
- Likelihood-ratio/score-function identity.
- Sequence-level reward and credit assignment to response tokens.
- Baselines and variance reduction.
- On-policy samples and why policy changes alter rollout distributions.
- Difference between reward, return, value, and advantage.

### Derive
For sampled completion y, derive:

R(x,y) * grad_theta log pi_theta(y|x)

Expand sequence log probability into the sum over generated response-token log probabilities. Derive why subtracting a baseline independent of the sampled completion can reduce variance without changing the expected gradient under the usual assumptions.

### Build
- Use a tiny causal LM or synthetic token policy to test the gradient estimator.
- Generate multiple completions for a small prompt set.
- Implement a deterministic reward for a narrow text task.
- Compute response-only log probabilities and a REINFORCE loss.
- Compare no baseline with a batch/group baseline.
- Test gradient flow and masks before model updates.

### Extension (optional)
Study variance reduction, reward normalisation, and sequence-level credit assignment in more depth.

### Gate
Show that the update is applied to language-model parameters and explain how sampled completions provide the learning signal.

---

## Week 07 — PPO for LLM post-training

**Goal:** understand PPO as used to update a language-model policy from generated completions.

### Study
- Old and current policy log probabilities for sampled response tokens.
- Token-level importance ratios.
- Clipped surrogate objective and advantages.
- Value/critic model and generalised advantage estimation (GAE).
- Reference policy and KL control in RLHF-style training.
- Policy loss, value loss, entropy, and KL penalty.
- Multiple optimisation epochs over a rollout batch and stale-sample risk.
- Textbook PPO versus practical LLM PPO implementations.

### Derive and calculate
- Token-level ratio from old/new log probabilities.
- Clipped objective for positive and negative advantages.
- A short GAE calculation.
- How response masks affect policy and value losses.
- Why PPO clipping differs from gradient clipping.
- Why reference-policy KL differs from the old-policy ratio.

### Build
- Implement PPO ratio and clipped surrogate functions on synthetic tensors.
- Test clipping, masks, advantage signs, and KL calculations.
- Implement value loss and a small GAE calculation.
- Trace a rollout batch from prompt sampling to response generation, scoring, old log-prob storage, and optimisation.
- Compare custom loss components with a maintained LLM post-training implementation such as TRL.
- Run a model-level experiment only if the actual Colab runtime supports it; otherwise complete tested loss-level work and analyse a documented trainer run.

### Deep dive (recommended)
PPO is one of the most technically dense modules. If needed, split it into:
1. objective, ratios, clipping, and reference KL;
2. value function, GAE, rollout storage, and a small end-to-end update.

### Gate
Explain every term in an LLM PPO update and identify which quantities are fixed during an optimisation epoch.

---

## Week 08 — Reward design and RL with verifiable rewards (RLVR)

**Goal:** validate the learning signal before using it to update a language model.

### Study
- Verifiable rewards, learned reward models, rubric rewards, and LLM-as-a-judge.
- Reward hacking and specification gaming.
- Reward composition, scaling, and conflicting objectives.
- Judge reliability, position bias, verbosity bias, and prompt sensitivity.
- Independent correctness labels and human spot checks.
- Exact-match, normalised numeric, symbolic, and structured validators.
- Sparse outcome rewards, answer extraction, and difficulty calibration.
- Why a correct final answer does not prove every intermediate reasoning step is valid.

### Build
1. Write a reward specification for one narrow language-model task.
2. Create adversarial and edge-case examples.
3. Generate a small synthetic arithmetic dataset with answer keys and easy/medium/hard labels.
4. Unit-test the verifier against correct, incorrect, malformed, equivalent-format, and adversarial outputs.
5. Evaluate the base model before training and inspect pass rates by difficulty.
6. Freeze train/validation/test prompts.
7. Compare reward scores with independent correctness labels.
8. Only after verifier tests pass, calculate rewards for sampled model completions and prepare an RLVR update.

### Extension (optional)
Calibrate task difficulty, test reward hacking more thoroughly, or run a small policy-gradient update with verifiable outcomes.

### Gate
Demonstrate at least one reward/verifier failure and show how independent evaluation detects it.

---

## Week 09 — Group Relative Policy Optimisation (GRPO)

**Goal:** understand and implement group-relative policy optimisation for LLM completions.

### Study
- Multiple sampled completions per prompt.
- Group reward mean and standard deviation.
- Relative advantage construction.
- Policy ratios, clipping, reference-policy regularisation, and response masks.
- PPO versus GRPO and the role of a learned critic.
- Degenerate groups with identical rewards.
- Length bias and normalisation choices.

### Derive and build
- Calculate group-relative advantages by hand.
- Implement advantage calculation and test zero-variance groups.
- Implement a simplified GRPO loss using synthetic token log probabilities.
- Verify response masks and sequence/token reductions.
- Compare the implementation with the paper and current TRL implementation.
- Run a small LoRA-based GRPO experiment only if compute and verifier quality permit.

### Deep dive (recommended if needed)
- Group size and reward variance.
- What happens when almost all completions are correct or incorrect.
- Length and normalisation bias.
- What Dr. GRPO and GSPO attempt to address; compare their objective definitions rather than treating them as mandatory recipes.

### Gate
Trace an LLM GRPO update from prompt to sampled completions, verified rewards, group advantages, masked token loss, and model update.

---

## Week 10 — Rollout mechanics, rejection sampling, and iterative SFT

**Goal:** understand how generated completions become training examples or policy-update data.

### Study
- Rollout sampling, temperature, top-p, stopping, and truncation.
- Policy versioning and rollout freshness.
- On-policy versus off-policy samples and policy staleness.
- Old-policy log probabilities and importance ratios.
- Sequence-level versus token-level objectives and reduction choices.
- Prompt batching, variable-length completions, padding, and response masks.
- Best-of-N sampling and rejection sampling.
- Selection bias, iterative SFT, and error amplification.

### Build
- Define a rollout record schema: prompt, completion tokens, model revision, generation config, old log probabilities where required, reward, termination reason, and step.
- Validate storage and model/config provenance.
- Simulate stale versus fresh rollout batches with synthetic log probabilities.
- Compare sum/mean sequence scoring on different completion lengths.
- Generate candidate completions, select with a deterministic verifier or audited rubric, and create a provenance-tracked SFT dataset.
- Fine-tune and compare against the prior checkpoint on held-out prompts.

### Extension (optional)
Study high-throughput generation infrastructure such as vLLM as a rollout-generation component. Running a production rollout cluster is not required.

### Gate
Explain how incorrect rollout bookkeeping can invalidate a policy update and whether rejection sampling improved held-out behaviour.

---

## Week 11 — Distillation, statistical evaluation, and final study

**Goal:** consolidate the methods in a reproducible post-training investigation.

### Study
- Teacher-generated demonstrations and response filtering.
- Hard-target SFT versus soft-target distillation.
- Logit matching and temperature.
- Teacher/student capacity gap and imitation limits.
- Paired evaluation and why prompts should be shared across checkpoints.
- Bootstrap confidence intervals for paired score differences.
- Multiple random seeds and run-to-run variance.
- Human evaluation protocol, judge-model caveats, and benchmark contamination.

### Build
- Generate a small teacher dataset and quality-check it.
- Train a small student on teacher completions; optionally compare hard/soft targets on a tiny compatible example.
- Create a paired evaluation table.
- Bootstrap confidence intervals for score differences.
- Compare at least two seeds for one affordable experiment where feasible.
- Perform error categorisation and representative example analysis.
- Write a concise technical report separating results, uncertainty, interpretation, and limitations.

### Final project
Choose one focused question, for example:
- Does higher-quality SFT data outperform a larger quantity of weaker demonstrations?
- How do DPO beta and response-length reduction affect preference optimisation?
- Does GRPO improve a calibrated arithmetic task beyond rejection sampling?
- Does iterative SFT improve a narrow task or amplify errors?
- What behaviour is retained or lost when distilling into a smaller student?

### Required artefacts
- Research question and hypothesis.
- Data card, licence notes, filtering, and split manifest.
- Baseline checkpoint and evaluation results.
- Reproducible training code/configuration.
- Unit tests for the central objective and data masks.
- Checkpoints/adapters and training logs.
- Paired evaluation, uncertainty estimates, and failure analysis.
- Technical report with limitations and reproduction instructions.

### Gate
Another person should be able to understand the method, inspect the code, reproduce the small-scale experiment, and see exactly what the evidence supports.

---

## Completion checklist

- [ ] Explain causal-LM training and token/sequence log probabilities.
- [ ] Curate an instruction dataset and produce stable, leakage-aware splits.
- [ ] Implement SFT and completion-only masking.
- [ ] Implement LoRA and verify parameter/gradient behaviour.
- [ ] Train and evaluate a pairwise reward model.
- [ ] Derive KL-regularised policy optimisation and DPO.
- [ ] Implement LLM-specific REINFORCE and PPO loss components.
- [ ] Compare selected DPO-family objectives.
- [ ] Validate rewards and construct reward-hacking tests.
- [ ] Implement an RLVR verifier and GRPO loss/advantages.
- [ ] Analyse rollout freshness, masks, and sequence/token reductions.
- [ ] Run rejection-sampling/iterative-SFT or distillation experiments.
- [ ] Report paired results and uncertainty.
- [ ] Complete a reproducible final post-training study.
