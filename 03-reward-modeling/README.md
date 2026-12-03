# Week 3 — Preference data and reward modelling

## Resources
- [Stanford MS&E 319 — Lectures 11–12](https://web.stanford.edu/class/msande319/)
- [InstructGPT paper](https://arxiv.org/abs/2203.02155)
- [Anthropic HH-RLHF dataset](https://huggingface.co/datasets/Anthropic/hh-rlhf)

## Theory to understand
- Chosen and rejected responses, pairwise preference data and the human-feedback pipeline.
- Bradley–Terry model and scalar reward scores.
- Reward-model architecture: language-model representation followed by a scalar reward head.
- Pairwise ranking loss, ranking accuracy and what a reward score does and does not mean.
- Distribution shift, annotator disagreement, response-length bias and reward over-optimisation.
- Why reward values are relative comparisons, not calibrated measures of truth or quality.

## Manual work
1. Derive P(chosen > rejected) = sigmoid(r_chosen - r_rejected).
2. Derive negative log-likelihood: -log(sigmoid(r_chosen-r_rejected)).
3. Calculate preference probabilities and losses for several reward-score pairs.
4. Explain what happens when the score difference is zero, positive or negative.
5. Show why adding the same constant to both scores does not change pairwise probability.
6. Explain why high pairwise accuracy does not prove the model captures every dimension of helpfulness.

## Implementation tasks
1. Inspect the HH-RLHF dataset card, licence, schema and examples. Start with about 2,000 pairs.
2. Create train/validation/test splits and inspect pairs for truncation, duplicates and inconsistent formatting.
3. Build a small encoder-based reward model first to learn the objective economically.
4. Implement scalar scores for chosen/rejected responses and pairwise loss directly in PyTorch.
5. Write batching, training, validation and checkpoint code.
6. Evaluate held-out pairwise accuracy and inspect false-preference examples.
7. Test for length, formatting and refusal-marker biases.
8. Extension: add a scalar reward head to a small causal LM and compare the design.

## Experiments
- Compare training loss with held-out pairwise accuracy.
- Inspect examples where the reward model ranks the rejected response higher.
- Compare performance across response-length buckets.
- Test whether superficial formatting or verbosity changes score without improving substance.
- Record at least five failure cases and classify likely causes.

## Deliverable
Reward-model notebook, pairwise-loss implementation, trained checkpoint, evaluation metrics, error analysis and report explaining limitations.

## Compute allocation
Laptop: derivation, dataset inspection, batching tests and unit tests. Colab: model training if required; start with a small encoder before attempting a causal-LM reward head.

## Part B — TRL assignment: `RewardTrainer`

1. Finish and test your own scalar reward head and pairwise ranking loss first.
2. Convert the same preference pairs into the dataset format required by the installed TRL `RewardTrainer`; inspect the chosen/rejected field names and tokenisation behaviour.
3. Train a small reward model using the same base checkpoint and preference split where architecture compatibility permits.
4. Evaluate both reward models on the same held-out pairs using pairwise accuracy, reward margins, and error examples.
5. Compare the loss definition, reward-head initialisation, padding/truncation, sequence scoring, optimiser settings, and trainable parameters. Do not interpret raw reward scales as directly comparable unless calibrated.

**Deliverable:** TRL RewardTrainer run/config, checkpoint, held-out ranking results, and implementation comparison.
