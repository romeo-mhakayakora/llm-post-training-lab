# Week 5 — Proximal Policy Optimisation (PPO) and its connection to RLHF

## Resources
- [Sharon Zhou — Fine-tuning and RL for LLMs](https://www.deeplearning.ai/courses/fine-tuning-and-reinforcement-learning-for-llms-intro-to-post-training)
- [Yale CPSC 4880 schedule](https://nlp.cs.yale.edu/cpsc4880/schedule/)
- [PPO paper](https://arxiv.org/abs/1707.06347)
- [OpenAI Spinning Up — PPO](https://spinningup.openai.com/en/latest/algorithms/ppo.html)

## Theory to understand
- Old and new policies, probability ratios and importance sampling.
- Clipped surrogate objective and why PPO limits overly large policy updates.
- Actor and critic networks and their separate responsibilities.
- Advantage estimation and Generalised Advantage Estimation (GAE).
- Value loss, entropy regularisation, rollout batches and multiple optimisation epochs.
- PPO's role in the classic RLHF pipeline, including reference policy and KL control conceptually.

## Manual work
1. Calculate old/new policy probability ratios for a short set of actions.
2. Calculate unclipped and clipped surrogate terms for positive and negative advantages.
3. Calculate returns and advantages on a short trajectory.
4. Work through a small GAE calculation and explain lambda.
5. Explain why clipping is not the same as clipping gradients.
6. Identify actor loss, critic loss and entropy term in a combined objective.

## Implementation tasks
1. Reuse the Week 4 environment so the comparison is controlled.
2. Implement actor and critic networks in PyTorch.
3. Implement rollout storage for observations, actions, rewards, terminal flags, old log-probabilities and value estimates.
4. Implement probability ratios, clipped policy loss, value loss and advantage estimation.
5. Add minibatch updates and multiple optimisation epochs over collected rollouts.
6. Train PPO in the same environment and log policy loss, value loss, entropy and episodic reward.
7. Compare results against Week 4 REINFORCE.

## Experiments
- Vary clipping epsilon and learning rate independently.
- Compare GAE lambda values and rollout lengths.
- Inspect policy loss, value loss, entropy and reward over time.
- Investigate at least one unstable run and describe symptoms such as policy collapse, value divergence or entropy collapse.
- Repeat selected runs with multiple seeds.

## Deliverable
PPO implementation, rollout buffer, REINFORCE comparison, metric plots, reproducible configuration and written explanation of each PPO component.

## Compute allocation
Laptop for algorithm implementation and environment training. Optional small Colab experiment to inspect an LLM-RLHF workflow; a full 0.5B PPO run is not required.
