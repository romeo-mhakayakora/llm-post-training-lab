# Week 8 — Proximal Policy Optimisation for LLM post-training

## Scope

PPO is studied as a method for updating a **language-model policy from sampled completions**. Prompts condition the policy; generated response tokens are the sampled actions; token log probabilities define likelihood ratios; and reward/advantage signals guide the update. No generic Gymnasium or CartPole project is part of this module.

## Resources
- [PPO paper](https://arxiv.org/abs/1707.06347)
- [Learning to Summarize from Human Feedback](https://arxiv.org/abs/2009.01325)
- [InstructGPT](https://arxiv.org/abs/2203.02155)
- [DeepLearning.AI — Fine-tuning and RL for LLMs](https://www.deeplearning.ai/courses/fine-tuning-and-reinforcement-learning-for-llms-intro-to-post-training)
- [TRL documentation](https://huggingface.co/docs/trl/index)

## Theory to understand
- Current policy and behaviour/old policy.
- Old and new response-token log probabilities.
- Importance ratio at token position t.
- Clipped surrogate objective and advantage signs.
- Actor and critic roles in PPO-style RLHF.
- Returns, value estimates, and Generalised Advantage Estimation (GAE).
- Reference policy and KL regularisation.
- Policy loss, value loss, entropy term, and KL penalty are distinct components.
- Multiple optimisation epochs over a rollout batch and the risk of stale samples.
- Textbook PPO versus practical LLM PPO implementations.

## Core objective

For a sampled response token, define:

r_t(theta) = exp(log pi_theta(y_t|x,y_<t) - log pi_old(y_t|x,y_<t))

The clipped policy objective uses the minimum of the unclipped and clipped ratio-weighted advantage terms. Implementations apply response masks so prompt and padding positions do not contribute. A reference-policy KL term may additionally constrain drift from the initial policy; it is not the same quantity as the old-policy importance ratio.

## Manual exercises
1. Calculate token-level ratios from old/new log probabilities.
2. Calculate clipped and unclipped objective terms for positive and negative advantages.
3. Calculate a short GAE sequence from supplied rewards and value estimates.
4. Explain the role of the critic and why it is not the same as the reference policy.
5. Explain why PPO clipping is not gradient clipping.
6. Calculate a sampled reference-policy KL estimate on a tiny token distribution.
7. Explain how truncation and incorrect response masks affect the update.

## Implementation tasks
1. Implement token-level ratio and clipped surrogate functions on synthetic tensors.
2. Implement and test response masks, advantage masks, and padding behaviour.
3. Implement value loss and a small GAE calculation on a toy token sequence.
4. Implement a sampled KL penalty against a frozen reference policy.
5. Create a rollout record for each prompt/completion, including model revision, generation settings, old log probabilities, reward, and termination reason.
6. Trace the complete update: prompt sampling → response generation → scoring → advantage/value calculation → policy update.
7. Compare the custom loss components with a maintained LLM post-training implementation such as TRL.
8. Run a small model-level experiment only if the available Colab GPU supports it. A tested loss-level implementation is an acceptable compute-constrained outcome; clearly distinguish it from full model training.

## Experiments
- Vary clipping epsilon and learning rate independently in loss-level or small-model trials.
- Compare KL coefficients and inspect reward/KL trade-offs.
- Compare one versus multiple optimisation epochs over the same rollout batch.
- Inspect policy loss, value loss, entropy, KL, reward, and held-out task metrics together.
- Investigate an unstable run and identify symptoms such as excessive KL, entropy collapse, reward hacking, or value instability.

## Deliverables
- Tested PPO loss components for token sequences.
- GAE/value calculation and reference-KL implementation.
- Rollout schema and an annotated update trace.
- Comparison with a maintained trainer implementation.
- Evaluation report with limitations.

## Completion gate
You can explain each term in an LLM PPO update, identify which policy generated the rollout, and show that prompt/padding tokens are correctly excluded.

## Part B — TRL PPO support check (version-gated assignment)

PPO APIs and support have changed across TRL releases. Do not assume that an old PPO tutorial or class is present in the pinned version.

1. Record the installed TRL version and inspect its current documentation/API for a maintained PPO workflow compatible with the selected causal LM and PEFT setup.
2. If a supported workflow exists, run a constrained comparison using the same policy family, task/reward function, and held-out evaluation set. Record every deviation from your custom PPO implementation.
3. If no suitable maintained trainer exists, do not install an arbitrary old release just to satisfy this task. Instead, inspect the closest official reference implementation/components and document the missing pieces and API mismatch.
4. In either case, compare the concepts and diagnostics: old/current log probabilities, ratio clipping, value/advantage handling, reference KL, rollout freshness, and evaluation.

**Deliverable:** versioned support investigation and either a genuine compatible TRL PPO comparison or a documented explanation of why the framework run is not available. Your custom PPO implementation remains mandatory.
