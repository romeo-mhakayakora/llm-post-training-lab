# Minimal Environment and Harness Contract

This contract is for the training experiments in Week 07. It is deliberately small and is not a general agent framework specification.

## Components

- **Policy:** model that receives an observation and emits an action.
- **Environment:** owns authoritative task state and exposes reset/step behaviour.
- **Harness:** adapts observations/actions, executes the allowed action interface, records events, and handles episode lifecycle.
- **Verifier/reward:** evaluates environment state independently of model text.
- **Trainer:** consumes demonstrations or policy-generated trajectories and updates model parameters.
- **Evaluator:** tests policies on held-out tasks and environment variations.

## Conceptual interface

```python
observation = env.reset(seed=seed)
done = False
while not done:
    action = policy(observation)
    observation, reward, done, info = harness.step(action)
```

The actual implementation should use the selected environment library's current API and document any API differences.

## Trajectory record

Each step should preserve:
- episode_id and step_index;
- observation presented to the policy;
- raw model output and parsed action;
- action validity;
- harness/tool result;
- next observation;
- step reward and terminal outcome;
- terminated/truncated flags;
- policy/model revision and sampling configuration.

## Integrity rules
- The environment, not the model, owns ground-truth state.
- A model statement such as “task completed” is not proof of completion.
- Invalid actions and tool errors must be recorded, not silently discarded.
- Distinguish true termination from time-limit truncation.
- Reset environment state between episodes.
- Never execute arbitrary generated commands on the host. Use constrained toy actions and isolated environments.
