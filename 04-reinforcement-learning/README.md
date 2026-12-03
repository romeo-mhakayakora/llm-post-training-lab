# Week 4 — Reinforcement-learning foundations and REINFORCE

## Resources
- [Sharon Zhou — Fine-tuning and RL for LLMs: Intro to Post-training](https://www.deeplearning.ai/courses/fine-tuning-and-reinforcement-learning-for-llms-intro-to-post-training)
- [Yale CPSC 4880 schedule](https://nlp.cs.yale.edu/cpsc4880/schedule/)
- [OpenAI Spinning Up](https://spinningup.openai.com/en/latest/)

## Theory to understand
- Markov decision processes: states, actions, transition dynamics, rewards and terminal states.
- Policies, action probabilities, trajectories and expected return.
- Discount factor, episodic return, value functions and baselines.
- Policy-gradient theorem and REINFORCE estimator.
- Why actions are sampled from a policy and why log-probabilities appear in the gradient.
- The connection between an environment interaction loop and language-model interaction.

## Manual work
1. Define state, action, transition, reward and terminal condition for a small environment.
2. Calculate discounted returns for a short trajectory using two discount factors.
3. Calculate action probabilities from a simple categorical policy.
4. Work through a policy-gradient update using a supplied reward and log-probability.
5. Derive the REINFORCE estimator and explain why a baseline can reduce variance without changing the expected gradient under usual conditions.
6. Explain the difference between reward, return, value and advantage.

## Implementation tasks
1. Create or use a small Gymnasium environment such as CartPole or a deterministic gridworld.
2. Define observation/action spaces and inspect reset/step behaviour.
3. Implement a policy network that outputs an action distribution and samples actions.
4. Collect trajectories containing observations, actions, rewards, terminal flags and log-probabilities.
5. Calculate discounted returns and implement REINFORCE directly in PyTorch.
6. Add a simple baseline and compare with the no-baseline version.
7. Train over multiple episodes and random seeds; save configuration and checkpoints.

## Experiments
- Compare learning rates and discount factors.
- Compare with and without a baseline.
- Record reward curves and variability across random seeds.
- Inspect a failed run and identify whether the issue is environment, reward, data collection or optimisation.

## Deliverable
Working REINFORCE implementation, environment definition, trajectory collector, training curves, reproducible configuration and explanation of how policy optimisation connects to RLHF.

## Compute allocation
Laptop. No LLM training is required. The goal is to understand RL-loop and policy-gradient mechanics before applying them to language models.
