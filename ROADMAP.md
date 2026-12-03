# 12-Week Practical LLM Post-Training Roadmap

This course teaches how to update pretrained language models after pretraining and determine whether those changes improve behaviour. Theory and practical engineering happen together every week. Practical building, training, evaluation, debugging, and experimentation receive the larger share of the workload.

This is not a generic reinforcement-learning course or an AI-agent architecture course. Prompts condition language-model policies; generated token sequences are actions; token log probabilities describe policy likelihood; and task scores, preference labels, or verifiers provide learning signals.

## How to work each week

Use this cycle for every major method:

1. Study the week's concepts, equations, assumptions, and failure modes.
2. Implement the central data transformations, loss functions, or update mechanics yourself in PyTorch.
3. Test tensor shapes, masks, token alignment, gradients, and numerical edge cases.
4. Integrate the implementation with a pretrained language model.
5. Train: run a real, small-scale experiment that updates model parameters.
6. Measure: compare the trained checkpoint with its starting checkpoint on held-out prompts/tasks.
7. Experiment: change at least one meaningful variable and compare outcomes.
8. Debug and document: inspect failures, save artefacts, and explain what happened.

A CPU smoke test or loss calculation on synthetic tensors is useful, but it is not a completed model-training experiment. For PPO and GRPO, a constrained but genuine small-model update is the target. If compute prevents that, document the exact blocker and do not present a smoke test as equivalent.

Plan roughly 8–12 focused hours per week as a starting point. Spend more time on the practical build/run/measure/debug cycle than on passive reading. Hours are flexible; acceptance criteria are not.

## Hardware and working setup

- Laptop: dataset inspection, cleaning, tokenisation, derivations, PyTorch loss implementations, unit tests, CPU smoke tests, log analysis, and report writing.
- Google Colab GPU: actual fine-tuning, response generation, reward-model training, and policy optimisation when the available GPU supports the run.
- Inspect the actual GPU model and free VRAM at the beginning of every Colab session.
- Start with small subsets, short context lengths, small microbatches, gradient accumulation, and LoRA/PEFT.
- Save checkpoints to persistent storage and test resume.
- Record package versions, hardware, runtime, seed, model revision, tokenizer, chat template, and generation settings.

## Core software stack

| Tool | Use |
|---|---|
| Python, Jupyter/Colab | Experiments and notebooks |
| PyTorch | Tensor operations, losses, training loops, tests |
| Hugging Face Transformers | Tokenizers and pretrained causal language models |
| Hugging Face Datasets | Dataset loading, filtering, mapping, and splits |
| PEFT | LoRA adapters and parameter-efficient training |
| TRL | The single post-training framework for Part B comparisons: SFT, reward modelling, DPO, and GRPO; verify release-specific support before attempting PPO or distillation |
| Accelerate | Device placement and training support |
| NumPy, pandas, matplotlib | Data inspection, metric analysis, and plots |
| pytest | Unit tests for losses, masks, data processing, and verifiers |
| Weights & Biases or TensorBoard | Optional experiment tracking; local CSV/JSON logs remain mandatory |

Pin package versions in the environment file and record them in every experiment. TRL APIs change; check the installed version's documentation before copying examples.

## Required two-stage workflow: PyTorch first, TRL second

This is a mandatory course design principle, not an optional extension. For each method, learn the mechanics by building them before relying on a high-level trainer.

### Part A — Build it yourself

1. Derive the objective and identify every quantity used by the update.
2. Implement the core data preparation, tokenisation/masking, log-probability or reward calculations, loss, and update logic in PyTorch.
3. Write unit tests for shapes, masks, token alignment, gradients, numerical stability, and edge cases.
4. Integrate the implementation with the selected pretrained causal language model.
5. Run an actual small-scale training experiment that updates model parameters—not only a synthetic loss calculation or CPU smoke test.
6. Evaluate the resulting checkpoint/adapter against the same starting checkpoint on held-out prompts/tasks.
7. Run at least one meaningful ablation and document failures, resource use, and limitations.

### Part B — Rebuild/run it with TRL

After Part A works, run the closest corresponding workflow using Hugging Face TRL, the single framework used throughout this course. Use PEFT for adapter-based runs where appropriate. Inspect the trainer source/docs and configuration rather than treating the trainer as a black box. Record the exact installed TRL, Transformers, PEFT, and Accelerate versions.

### Part C — Compare the two implementations

Keep the base checkpoint, data splits, tokenizer/chat template, evaluation set, and generation settings aligned wherever possible. Compare:
- held-out task metrics and representative generations;
- training objective and loss reduction/masking conventions;
- policy/reference log probabilities and KL handling where relevant;
- trainable parameter count, memory, runtime, and stability;
- defaults and abstractions supplied by TRL;
- implementation differences that make the runs non-identical.

Do not expect numerical identity if the implementations use different defaults or algorithms. Explain the differences rather than hiding them. A framework run is not a substitute for the from-scratch run, and a trainer that does not exist in the pinned release must not be fabricated or implied.

### Trainer map and honest exceptions

| Week/method | Part A — required custom work | Part B — TRL route |
|---|---|---|
| 00 Foundations | Tokenisation, causal label shift, response masks, masked loss, sequence log probabilities, tests | Inspect Transformers/TRL trainer data flow; run a minimal trainer workflow to understand the abstraction. |
| 01 SFT | Data pipeline, collator, completion-only masking, SFT loss and training loop | `SFTTrainer` |
| 02 LoRA | LoRA linear layer, adapter integration, gradient/parameter tests | `SFTTrainer` + PEFT `LoraConfig` |
| 03 Reward modelling | Scalar reward head, pairwise ranking loss, reward-model training | `RewardTrainer` |
| 04 KL/DPO foundations | KL, sequence log probabilities, log-ratios, Bradley–Terry and DPO derivation/tests | Inspect TRL DPO implementation/data flow; no separate trainer run is required this foundations week. |
| 05 DPO | DPO objective, chosen/rejected log probabilities, custom training loop | `DPOTrainer` |
| 06 REINFORCE | Rollouts, verifier rewards, sequence log probabilities, baseline and policy-gradient update | No forced one-to-one trainer. Keep the custom loop; use relevant supported TRL components only if useful and document the limitation. |
| 07 PPO | Actor/critic or value head, ratios, clipping, GAE, KL, rollout storage and update | Verify the pinned release's actual PPO support/API. If no suitable maintained trainer exists, do not invent one; document the supported reference/components and keep custom PPO as the required implementation. |
| 08 RLVR | Task generator, independent verifier, reward audit and policy update | RLVR is not a unique trainer. Use the verifier as a custom reward function in the supported GRPO workflow in Week 09, where appropriate. |
| 09 GRPO | Group sampling, relative advantages, loss, masking and policy update | `GRPOTrainer` with custom verifier reward function |
| 10 Rejection sampling / iterative SFT | Candidate generation, scoring, selection, provenance and dataset creation | Use `SFTTrainer` for the selected-data fine-tuning stage; sampling/selection remains custom. |
| 11 Distillation | Teacher data, student objective, hard-target SFT and optional soft-target/logit loss | Use a TRL distillation trainer only if the pinned release supports the exact setup; otherwise compare custom distillation with `SFTTrainer` on hard teacher targets. |

**Important distinctions:** RLVR describes the source/design of the reward signal; it is not a separate trainer. Rejection sampling is a data-generation/selection procedure followed by SFT. REINFORCE and PPO must remain honest about trainer support in the exact pinned TRL release. Do not add Axolotl, OpenRLHF, or verl as parallel course frameworks; TRL is the single framework comparison target.

## Model ladder

Use these as candidates, not mandatory dependencies. Check model cards, licences, revisions, architecture support, tokenizer, and chat template before use.

| Role | Candidate | Practical use |
|---|---|---|
| Tiny debugging model | SmolLM2-135M | Forward passes, masks, loss tests, quick generation |
| Small trainable model | SmolLM2-360M | SFT, LoRA, distillation, constrained policy experiments |
| Main experiment candidate | Qwen2.5-0.5B Base | SFT and controlled post-training experiments |
| Instruction-policy candidate | Qwen2.5-0.5B-Instruct or your own SFT checkpoint | Preference and reward-based experiments where appropriate |
| Optional scale-up | Qwen2.5-1.5B | Selected validation only if compute permits |

Do not silently switch starting checkpoints during an algorithm comparison. A base model and an instruction-tuned model are not interchangeable baselines.

## Dataset catalogue and when to use each one

Download only the subset needed for the current experiment. Inspect the current dataset card, licence, schema, configuration, provenance, and revision before use.

| Dataset | Use in the course | Notes |
|---|---|---|
| [Capybara](https://huggingface.co/datasets/trl-lib/Capybara) | Instruction/SFT practice (Weeks 00–02) | Inspect demonstrations and licence; filter malformed, duplicated, or overlong examples. |
| [UltraFeedback Binarized](https://huggingface.co/datasets/trl-lib/ultrafeedback_binarized) | Chosen/rejected preference pairs for reward modelling and DPO (Weeks 03–05) | Inspect pair construction and whether labels originate from human or model/judge preferences. |
| [Anthropic HH-RLHF](https://huggingface.co/datasets/Anthropic/hh-rlhf) | Optional alternative preference/reward-modelling comparison (Week 03) | Historical dataset; preferences are not universal or noise-free. |
| Synthetic arithmetic/structured-output tasks | Deterministic rewards for REINFORCE, RLVR, and GRPO (Weeks 06–09) | Generate train/validation/test splits, answer keys, difficulty labels, and verifier tests. |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | Optional held-out arithmetic diagnostic (Weeks 08–09, 11) | Use a documented subset; test answer extraction and do not tune on held-out test data. |
| [IFEval](https://github.com/google-research/ifeval) | Instruction-following evaluation (Weeks 00–02 and final comparisons) | Use constraints/checkers appropriately; evaluation data is not automatically SFT data. |
| [MMLU](https://huggingface.co/datasets/cais/mmlu) | Optional broad-knowledge diagnostic | A tiny subset is only a diagnostic, not a representative benchmark result. |

### Recommended starter sizes

These are starting caps for learning and debugging, not claims about ideal training sizes:
- SFT: inspect 500–2,000 examples; start with 500–1,000 for the first run.
- Preference pairs: start with 1,000–3,000 inspected pairs for reward modelling/DPO.
- RLVR: start with a few hundred generated tasks, stratified by difficulty; freeze separate validation/test sets.
- Evaluation: start with 50–200 fixed prompts/tasks per narrow experiment, report exact counts, and expand if compute/time allows.

Reduce these sizes if memory, runtime, or data quality requires it. Quality, split integrity, and careful evaluation matter more than dataset size.

## Recurring experiment protocol

Every experiment should preserve:
- Research question and hypothesis.
- Exact model ID/revision, tokenizer, and chat template.
- Dataset ID/revision, licence, filtering, sample counts, and split manifest.
- Training config, package versions, random seed, hardware, runtime, and memory observations.
- Baseline and post-training checkpoint/adapter.
- Training logs and metrics in CSV or JSON.
- Held-out evaluation prompts/tasks and raw model outputs.
- Method-specific metrics plus qualitative success/failure examples.
- A short report: what changed, what did not, likely causes, limitations, and next experiment.

Keep evaluation prompts and generation settings fixed when comparing checkpoints. Use multiple seeds when feasible. For small test sets, report counts and uncertainty; do not overclaim from tiny score differences.

Suggested artefact layout:

    experiments/
      week-XX-method/
        config.yaml
        data_manifest.json
        metrics.csv
        evaluation.json
        samples.jsonl
        README.md
        checkpoints-or-adapter/

---

## Week 00 — Foundations, data handling, and baseline evaluation

**Study:** pretrained versus post-trained models; tokenisation; chat templates; causal next-token prediction; logits and labels; teacher forcing; attention, padding, and response masks; token and sequence log probabilities; cross-entropy; training loops; evaluation design.

**Datasets/models/tools:** Capybara sample; SmolLM2-135M; PyTorch, Transformers, Datasets, Jupyter, pytest.

**Build and run:**
1. Set up the environment and record package versions.
2. Inspect a small Capybara sample: schema, licence, prompt/response lengths, duplicates, malformed records, and quality.
3. Tokenise examples using the model tokenizer and inspect the chat template.
4. Implement causal label shifting, masked cross-entropy, and response-only sequence log probabilities in PyTorch.
5. Write tests for off-by-one errors, padding, response masks, truncation, and sum-versus-mean sequence reduction.
6. Run baseline generation on a fixed prompt suite; save prompts, outputs, settings, and scores.

**Experiment:** compare generation settings on the same prompts and explain why decoding changes are not parameter updates.

**Deliverables:** working environment, data-inspection notebook, tested loss/log-probability module, fixed baseline set, and reproducible run folder.

**Acceptance check:** explain how a completion token's log probability is calculated and show that prompt/padding tokens are excluded from response-only calculations.

## Week 01 — Supervised fine-tuning (SFT)

**Study:** instruction data quality; supervised demonstrations; causal-LM objective; teacher forcing; full-sequence versus completion-only loss; learning rate, warm-up, batch size, gradient accumulation, overfitting, and catastrophic forgetting.

**Datasets/models/tools:** filtered Capybara subset; SmolLM2-360M or Qwen2.5-0.5B Base; PyTorch, Transformers, Datasets. Use TRL SFTTrainer as a comparison, not as a substitute for understanding the loss.

**Build and run:**
1. Create a data-cleaning pipeline with explicit filters and logged removal reasons.
2. Create stable prompt-level train/validation/test splits.
3. Implement a minimal SFT training loop with completion-only masking, validation, checkpointing, and resume.
4. Unit-test labels, masks, loss, and checkpoint reload.
5. Train a small model/adapter using Colab if needed.
6. Evaluate original and fine-tuned checkpoints on the same held-out prompts.
7. Inspect examples where loss improved but instruction-following did not.

**Experiments:** compare completion-only loss with full-sequence loss, or compare two learning rates while keeping starting checkpoint, data, and token budget fixed.

**Deliverables:** data card, split manifest, tested training code, checkpoint/adapter, training curves, paired evaluation, and failure analysis.

**Acceptance check:** demonstrate a real parameter update and explain what was masked and why.

## Week 02 — LoRA and parameter-efficient fine-tuning

**Study:** low-rank updates, rank, scaling, initialisation, target modules, adapter dropout, frozen base weights, trainable parameter counts, and limitations. For a frozen matrix W, understand W' = W + (alpha/r)BA, with A shaped (r, input dimension) and B shaped (output dimension, r).

**Datasets/models/tools:** reuse Week 01 SFT data and starting checkpoint; PyTorch, PEFT, Transformers, pytest.

**Build and run:**
1. Implement a LoRA linear layer yourself.
2. Test output shapes, zero-initialised update behaviour, frozen base weights, adapter gradients, and parameter counts.
3. Compare the manual layer with PEFT on the same small model.
4. Train LoRA adapters with at least two ranks.
5. Compare target-module choices where the architecture supports them.
6. Evaluate adapters against the same baseline.

**Experiments:** rank and target-module ablations. Record trainable parameter count, runtime, memory, training loss, and held-out behaviour.

**Deliverables:** tested LoRA module, PEFT comparison, adapter checkpoints, experiment table, and report.

**Acceptance check:** explain shapes and gradient flow through the low-rank update and show measured parameter savings.

## Week 03 — Preference data and reward modelling

**Study:** preference pairs; chosen/rejected responses; Bradley–Terry model; pairwise ranking loss; reward margins; pairwise accuracy; calibration limits; label noise; length/style/position bias; reward hacking.

**Datasets/models/tools:** UltraFeedback Binarized as main source; optional Anthropic HH-RLHF comparison; compatible pretrained backbone; Transformers, Datasets, PyTorch, and TRL RewardTrainer for comparison.

**Build and run:**
1. Inspect preference pairs manually and measure prompt/response lengths.
2. Filter malformed, duplicate, and unusable pairs; document judge/annotator provenance.
3. Tokenise chosen/rejected responses consistently.
4. Add a scalar reward head to a small pretrained backbone.
5. Implement pairwise loss yourself and test signs, shapes, and gradients.
6. Train a small reward model on a documented subset.
7. Evaluate pairwise accuracy and reward margins on held-out pairs.
8. Inspect cases where the reward model prefers a longer, polished, but less correct answer.

**Experiments:** compare reward-model performance across data subsets or inspect whether length correlates with reward.

**Deliverables:** preference data card, tested reward loss, trained reward checkpoint, held-out metrics, ranked examples, and reward failure report.

**Acceptance check:** show learned pairwise ranking signal while explaining why reward scores are not objective truth.

## Week 04 — KL-regularised optimisation and DPO foundations

**Study:** reward maximisation with a KL constraint/penalty; reference policy; partition function; optimal-policy derivation; implicit reward; Bradley–Terry preference likelihood; cancellation of prompt-dependent normalisation; DPO derivation.

**Datasets/models/tools:** Week 03 preference data and fixed policy/reference pair; PyTorch, Transformers, NumPy, matplotlib.

**Build and run:**
1. Derive the optimal policy and implicit reward step by step.
2. Implement token-level and sequence-level log probabilities for policy and reference.
3. Implement a KL estimator/diagnostic and compare it with a direct categorical toy calculation.
4. Plot how beta changes KL-regularised updates in a toy distribution.
5. Implement DPO preference-probability calculations from policy/reference log probabilities.
6. Unit-test reference-policy equality, chosen/rejected ordering, beta behaviour, and numerical stability.
7. Run controlled calculations on real model/preference examples.

**Experiments:** vary beta in the toy analysis and inspect how policy/reference log-ratio differences affect implicit reward.

**Deliverables:** derivation notebook, tested KL/log-ratio functions, DPO algebra notebook, and explanation of assumptions.

**Acceptance check:** derive DPO from the KL-regularised objective and explain why the prompt-only normalisation term cancels.

## Week 05 — DPO implementation and preference-optimisation variants

**Study:** DPO loss; reference model; beta; chosen/rejected sequence log probabilities; response masking; sequence reduction; IPO, KTO, and SimPO objective differences.

**Datasets/models/tools:** UltraFeedback Binarized subset; Week 01 SFT policy as initial policy where appropriate; frozen reference checkpoint; PEFT, Transformers, PyTorch, TRL DPOTrainer.

**Build and run:**
1. Implement DPO loss from scratch using response-only sequence log probabilities.
2. Test token alignment, padding, prompt masking, chosen/rejected ordering, beta, and reference-policy equality.
3. Compare custom loss against TRL on the same tiny batch.
4. Train a LoRA DPO adapter on a small preference subset in Colab.
5. Evaluate DPO against its starting policy on frozen held-out prompts and preference pairs.
6. Inspect wins, regressions, verbosity changes, repetition, and formatting failures.

**Experiments:** beta ablation and one data-quality/filtering comparison. Implement IPO/KTO/SimPO loss calculations on controlled batches; full training of every variant is optional.

**Deliverables:** tested custom DPO objective, TRL comparison, trained adapter, beta/data ablation, and evaluation report.

**Acceptance check:** show an actual DPO parameter update and explain how chosen-versus-rejected log-ratios changed.

## Week 06 — REINFORCE and policy gradients for language models

**Study:** expected reward objective; likelihood-ratio/score-function identity; sequence log probability; assigning sequence reward to response tokens; baselines; variance; on-policy rollouts; reward, return, value, and advantage.

**Datasets/models/tools:** synthetic arithmetic or structured-answer tasks with deterministic checks; Week 01 SFT policy or compatible small instruction model; PyTorch, Transformers, PEFT.

**Build and run:**
1. Implement a task generator with known answers and difficulty labels.
2. Implement an independent verifier and test correct, incorrect, malformed, and equivalent-format answers.
3. Sample multiple completions per prompt.
4. Store prompt, completion, token IDs, response mask, policy revision, generation settings, reward, and termination reason.
5. Calculate response-only sequence log probabilities.
6. Implement REINFORCE with and without a baseline.
7. Apply policy-gradient updates to a small model/adapter.
8. Evaluate on frozen held-out tasks.

**Experiments:** compare no baseline versus a batch baseline; inspect reward variance, pass rate, response length, and failures.

**Deliverables:** task generator, tested verifier, rollout dataset, custom REINFORCE update, trained adapter/checkpoint, metrics, and failure analysis.

**Acceptance check:** trace a sampled response from generation through reward and log probability to a real parameter update.

## Week 07 — PPO for LLM post-training

**Study:** old/current policy; token-level importance ratios; clipped surrogate objective; advantages; value/critic model; GAE; reference-policy KL; entropy; multiple optimisation epochs; rollout freshness; PPO clipping versus gradient clipping.

**Datasets/models/tools:** Week 06 verifiable language task and same policy family; PyTorch, Transformers, PEFT, Accelerate. Use TRL PPO tooling as a reference after understanding components.

**Build and run:**
1. Implement and test token-level probability ratios and clipped surrogate loss.
2. Implement and test value loss, GAE, response masks, and reference KL diagnostics.
3. Build rollout records containing prompt, response, old log probabilities, reward, values, masks, model revision, and generation settings.
4. Implement a small actor/value training pipeline; document whether the value head is shared or separate.
5. Run a genuine small-model PPO update on the language task, using LoRA or another feasible setup.
6. Monitor policy loss, value loss, reward, KL, entropy, response length, clipping fraction, and held-out success.
7. Debug unstable updates, reward collapse, KL spikes, and stale rollouts.
8. Compare with the Week 06 REINFORCE baseline.

**Experiments:** compare at least two controlled settings, such as KL strength or clipping range.

**Deliverables:** tested PPO components, rollout pipeline, actual small-model PPO checkpoint/adapter, metric plots, REINFORCE comparison, and debugging report.

**Acceptance check:** show the complete path from rollout to advantage calculation and PPO parameter update. A synthetic-tensor loss test alone does not pass.

## Week 08 — Reward design and RL with verifiable rewards (RLVR)

**Study:** verifiable versus learned/judge rewards; reward specification; sparse rewards; answer extraction; verifier reliability; task difficulty; reward hacking; train/test leakage; generalisation.

**Datasets/models/tools:** synthetic arithmetic and structured-output tasks; optional small GSM8K training subset after verifying answer extraction; small policy from earlier weeks; Python, pytest, PyTorch, Transformers.

**Build and run:**
1. Build a reusable harness that generates tasks, samples model completions, invokes verifiers, records rewards, and exports rollout batches.
2. Create easy/medium/hard task tiers and freeze train/validation/test splits.
3. Write adversarial verifier tests for malformed answers, equivalent forms, extra text, wrong units, boundary cases, and answer-parser exploits.
4. Compare verifier outputs against independently calculated answer keys.
5. Measure base-policy pass rate by difficulty before training.
6. Use verified outcomes as rewards in a genuine small policy-gradient update.
7. Evaluate on held-out tasks and inspect reward hacking and generalisation failures.

**Experiments:** compare exact-match with a more robust normalising verifier; test whether reward gains transfer to held-out tasks.

**Deliverables:** task/verifier harness, tests, task dataset and manifest, actual RLVR-trained model/adapter, pass-rate metrics, and reward-hacking report.

**Acceptance check:** demonstrate that rewards from generated language-model responses are used to update model parameters.

## Week 09 — Group Relative Policy Optimisation (GRPO)

**Study:** group sampling per prompt; group reward mean/standard deviation; relative advantages; policy ratios; clipping; KL/reference policy; response masks; zero-variance groups; length bias; differences from PPO and critic-based methods.

**Datasets/models/tools:** Week 08 verified task generator and fixed policy family; PyTorch, Transformers, PEFT, TRL GRPOTrainer for comparison.

**Build and run:**
1. Sample multiple completions per prompt and store explicit groups.
2. Implement group-relative advantage calculation; test positive, negative, identical, and zero-variance reward groups.
3. Implement GRPO loss, token masks, and the chosen reduction convention.
4. Compare custom loss/advantages with a reference implementation on a controlled batch.
5. Run genuine small-model GRPO training with verified rewards.
6. Track reward/pass rate, KL, response length, group reward spread, zero-variance frequency, and held-out performance.
7. Inspect verifier exploitation and length changes that do not improve correctness.

**Experiments:** compare two group sizes and investigate one reward/length-normalisation choice. Read Dr. GRPO and GSPO for context; implementing every variant is not mandatory.

**Deliverables:** tested GRPO components, group rollout dataset, actual trained adapter/checkpoint, group-size comparison, metric plots, and failure analysis.

**Acceptance check:** demonstrate group sampling → verification → advantage → policy update on a language model.

## Week 10 — Rollouts, rejection sampling, and iterative SFT

**Study:** rollout provenance; generation settings; policy versions; stale data; best-of-N; rejection sampling; selection bias; synthetic-data quality; iterative SFT; error amplification.

**Datasets/models/tools:** prompts from Capybara or the narrow verifiable task; generated completions from your own checkpoint; deterministic verifier or audited rubric; Transformers, Datasets, PEFT.

**Build and run:**
1. Define a rollout schema with prompt, completion, token IDs, model revision, generation settings, score, verifier result, and run ID.
2. Generate N candidates per prompt and save every candidate, not only selected outputs.
3. Implement best-of-N/rejection sampling using a deterministic verifier where possible.
4. Audit selected and rejected completions manually.
5. Build a provenance-tracked synthetic SFT dataset.
6. Fine-tune a new adapter/checkpoint on selected completions.
7. Compare baseline, direct post-training checkpoint, and iterative-SFT checkpoint on the same held-out prompts.
8. Categorise where selection improves quality and where it amplifies systematic mistakes.

**Experiments:** vary N or selection threshold; report compute cost and quality together.

**Deliverables:** rollout store, selection script, curated synthetic dataset, iterative-SFT checkpoint, comparison table, and data-quality report.

**Acceptance check:** show selected completions are traceable to their generating model and evaluate whether the next SFT iteration improved held-out behaviour.

## Week 11 — Distillation, evaluation, and research reproduction

**Study:** teacher/student setup; teacher-generated demonstrations; hard-target SFT; soft-target/logit distillation; temperature; capacity gap; paired evaluation; bootstrap confidence intervals; multiple seeds; benchmark contamination and limitations.

**Datasets/models/tools:** best suitable earlier checkpoint as teacher; SmolLM2-135M or 360M as student; Transformers, PyTorch, Datasets, NumPy, pandas, matplotlib.

**Build and run:**
1. Generate a teacher dataset with prompts, outputs, model revision, decoding settings, and filtering provenance.
2. Audit outputs for correctness, diversity, and failure patterns.
3. Train a student using hard-target SFT on teacher demonstrations.
4. If feasible, implement a small soft-target/logit-distillation comparison on a compatible teacher/student setup.
5. Evaluate teacher, student, and original baseline on the same held-out prompts.
6. Calculate paired score differences and bootstrap uncertainty where sample size permits.
7. Reproduce one small, clearly scoped result from a post-training paper using available compute/data.
8. Write a report with methods, implementation, results, limitations, and reproduction gaps.

**Experiments:** compare student performance against teacher and baseline; measure what is retained, lost, or improved.

**Deliverables:** teacher dataset, student checkpoint, distillation implementation, paired evaluation, small research reproduction, and final technical report.

**Acceptance check:** another learner can follow the documented steps, inspect the evidence, and understand exactly which claims the experiment supports.

---

## Final portfolio requirements

By the end, the repository should contain:
- A clean, documented environment and reproducible experiment conventions.
- Data cards and split manifests for each dataset used.
- Tested implementations of causal-LM loss/masking, LoRA, reward-model loss, DPO, REINFORCE, PPO components, verifier logic, and GRPO components.
- Actual small-model training runs for SFT, LoRA, reward modelling, DPO, policy gradients/PPO, RLVR, GRPO, iterative SFT, and distillation, subject to documented compute constraints.
- Baseline-versus-post-training evaluations with raw outputs and metrics.
- Ablation tables, plots, failure analyses, and experiment reports.
- A final research-style report distinguishing implementation success, measured behavioural improvement, and limitations.

The goal is not to claim that a 135M–500M experiment reproduces frontier-scale RLHF. The goal is to understand and build the mechanics correctly, run defensible small-scale experiments, and diagnose their limitations.
