# Weeks 9–10 — DPO and preference-optimisation variants

## Scope

This module covers direct optimisation from preference comparisons and selected DPO-family methods. It builds on the KL-regularised policy objective derived in Week 06 of the roadmap. The central goal is to understand the mathematics and implement sequence-level preference losses for language models.

## Resources
- [DPO paper](https://arxiv.org/abs/2305.18290)
- [IPO paper](https://arxiv.org/abs/2310.12036)
- [KTO paper](https://arxiv.org/abs/2402.01306)
- [SimPO paper](https://arxiv.org/abs/2405.14734)
- [UltraFeedback Binarized dataset](https://huggingface.co/datasets/trl-lib/ultrafeedback_binarized)
- [TRL documentation](https://huggingface.co/docs/trl/index)

## Part A — Derive DPO

### Starting point: KL-regularised reward maximisation

For a prompt x, consider the idealised objective:

E_{y~pi(.|x)}[r(x,y)] - beta * KL(pi(.|x) || pi_ref(.|x))

Under the usual idealised assumptions, the optimal policy has the form:

pi*(y|x) = (1/Z(x)) * pi_ref(y|x) * exp(r(x,y)/beta)

Rearrange the expression to write the implicit reward, up to a prompt-dependent normalising term:

r(x,y) = beta * log(pi*(y|x)/pi_ref(y|x)) + beta * log Z(x)

Now apply a Bradley–Terry preference model:

P(y_w > y_l | x) = sigmoid(r(x,y_w) - r(x,y_l))

The prompt-only normalising term cancels between chosen and rejected completions. Substituting the implicit rewards yields the DPO probability:

P(y_w > y_l | x)
= sigmoid(beta * [log(pi(y_w|x)/pi_ref(y_w|x))
                 - log(pi(y_l|x)/pi_ref(y_l|x))])

The negative log-likelihood over preference pairs is the DPO loss:

L_DPO = -log sigmoid(beta * [log-ratio_w - log-ratio_l])

Be explicit about the assumptions: the derivation uses an idealised KL-regularised optimum and a preference model of the Bradley–Terry form. DPO does not mean that all preference data are unbiased or that the learned policy is guaranteed to be safe or universally better.

### Manual exercises
1. Derive each line above from the KL-regularised objective.
2. Explain why the prompt-dependent partition term cancels in a pairwise comparison.
3. Calculate chosen and rejected policy/reference sequence log probabilities.
4. Calculate the log-ratio margin and DPO loss.
5. Compare a policy that increases chosen likelihood relative to the reference with one that increases rejected likelihood.
6. Explain how beta changes sensitivity to the margin.
7. Explain why response masks and consistent tokenisation are essential.

## Part B — Implement DPO

1. Inspect the preference dataset card, licence, schema, and examples.
2. Begin with a small subset (for example, 1,000–1,500 pairs); record the actual selected count and filtering.
3. Create prompt-level train/validation/test splits and inspect chosen/rejected quality.
4. Start policy and reference from the same documented SFT checkpoint; freeze the reference.
5. Implement response-only sequence log probability with correct causal shifting and masking.
6. Implement DPO loss in PyTorch and test on synthetic logits before training.
7. Add tests for padding, truncation, empty responses, chosen/rejected ordering, and sequence reduction.
8. Fine-tune with LoRA on Colab only if the available runtime supports it.
9. Save adapter, configuration, model revision, tokenizer/template, and evaluation outputs.

## Part C — Selected preference-optimisation variants

The following methods are a comparison topic, not a requirement to train every variant at model scale.

| Method | Main distinction to investigate |
|---|---|
| IPO | Uses a different preference objective/regularisation perspective; study its assumptions and target margin |
| KTO | Uses desirable/undesirable feedback rather than requiring only paired chosen/rejected comparisons |
| SimPO | Uses a reference-free objective with length-normalised sequence scoring and a target reward margin |

For each method:
1. Read the original paper's objective and assumptions.
2. Identify whether it requires a reference model and what feedback format it consumes.
3. Implement the loss on synthetic tensors or use a maintained implementation for comparison.
4. Unit-test signs, dimensions, masking, and sequence reduction.
5. Explain how the objective differs from DPO; do not assume the methods are interchangeable.

## Experiments

- Compare DPO beta values on identical data and starting checkpoints.
- Track held-out preference accuracy, response length, validation loss, and qualitative behaviour.
- Inspect whether the model becomes overly terse, verbose, repetitive, or formulaic.
- Compare one selected variant with DPO only when compute and data quality permit.
- Use paired prompts and report uncertainty; do not infer a reliable gain from a tiny unpaired score difference.

## Deliverables

- Written KL-regularised objective-to-DPO derivation.
- Tested response-only sequence log-probability function.
- DPO loss implementation and unit tests.
- Small preference-training experiment or clearly labelled loss-level experiment.
- Variant comparison note covering IPO, KTO, and SimPO.
- Fixed-prompt evaluation and beta/variant analysis report.

## Compute allocation

Laptop: derivations, dataset inspection, synthetic logits, loss tests, and analysis. Colab: model-level DPO/variant training. Use short sequence lengths, small microbatches, gradient accumulation, and adapters where appropriate.

## Completion gate

You can derive DPO from the KL-regularised objective, implement its sequence-level loss without relying on a trainer abstraction, and explain the distinct assumptions of IPO, KTO, and SimPO.
