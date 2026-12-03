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

### 1. Start with KL-regularised reward maximisation

For a prompt $x$, consider the idealised objective:

$$
\mathbb{E}_{y\sim\pi(\cdot\mid x)}[r(x,y)]
-
\beta\,D_{\mathrm{KL}}\!\left(
\pi(\cdot\mid x)\,\|\,\pi_{\mathrm{ref}}(\cdot\mid x)
\right)
$$

Here, $\pi$ is the policy being optimised, $\pi_{\mathrm{ref}}$ is the fixed reference policy, $r(x,y)$ is the reward, and $\beta>0$ controls the KL penalty.

### 2. Write the idealised optimal policy

Under the usual idealised assumptions:

$$
\boxed{
\pi^*(y\mid x)
=
\frac{1}{Z(x)}\,
\pi_{\mathrm{ref}}(y\mid x)
\exp\!\left(\frac{r(x,y)}{\beta}\right)
}
$$

The normalising term $Z(x)$ depends on the prompt, not on the completion.

### 3. Rearrange to obtain the implicit reward

Taking the natural logarithm and rearranging gives:

$$
\boxed{
r(x,y)
=
\beta\log
\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}
+
\beta\log Z(x)
}
$$

### 4. Apply the Bradley–Terry preference model

Let $y_w$ be the chosen completion and $y_l$ the rejected completion. The Bradley–Terry model gives:

$$
P(y_w\succ y_l\mid x)
=
\sigma\!\left(r(x,y_w)-r(x,y_l)\right)
$$

Substitute the implicit rewards:

$$
\begin{aligned}
P(y_w\succ y_l\mid x)
=\sigma\Bigg(
&\beta\log\frac{\pi^*(y_w\mid x)}
{\pi_{\mathrm{ref}}(y_w\mid x)}
+\beta\log Z(x)\\
-&\beta\log\frac{\pi^*(y_l\mid x)}
{\pi_{\mathrm{ref}}(y_l\mid x)}
-\beta\log Z(x)
\Bigg)
\end{aligned}
$$

The prompt-dependent normalising terms cancel:

$$
\beta\log Z(x)-\beta\log Z(x)=0
$$

Therefore:

$$
\boxed{
P(y_w\succ y_l\mid x)
=
\sigma\!\left(
\beta\left[
\log\frac{\pi^*(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}
-
\log\frac{\pi^*(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}
\right]
\right)
}
$$

### 5. Obtain the DPO loss

In training, the optimal policy is represented by the current parameterised policy $\pi_\theta$. The model's preference probability is:

$$
P_\theta(y_w\succ y_l\mid x)
=
\sigma\!\left(
\beta\left[
\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}
-
\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}
\right]
\right)
$$

The negative log-likelihood for one preference pair is the DPO loss:

$$
\boxed{
\mathcal{L}_{\mathrm{DPO}}(\theta)
=
-\log\sigma\!\left(
\beta\left[
\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}
-
\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}
\right]
\right)
}
$$

For a dataset of preference pairs, average this loss over the examples.

**Key interpretation:** DPO increases the chosen completion's log-probability relative to the reference policy, compared with the rejected completion. It learns directly from preference pairs without separately fitting a reward model and then running an explicit RL optimisation loop.

### Assumptions and limitations

The derivation uses an idealised KL-regularised optimum and a Bradley–Terry preference model. It does not imply that preference data are unbiased, that the reward captures every dimension of quality, or that the resulting policy is guaranteed to be safe or universally better.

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

## Part B — TRL assignment: `DPOTrainer`

1. Complete the custom DPO objective, response-only log-probability calculation, tests, and real training run first.
2. Prepare the same prompt/chosen/rejected examples in the installed TRL DPO dataset format. Check whether the trainer expects conversational or standard prompt-completion fields.
3. Configure `DPOTrainer` with an explicit beta, reference-policy strategy, maximum prompt/completion lengths, loss type, and other relevant settings. Record defaults rather than silently relying on them.
4. Run a small DPO job from the same policy/reference starting point where feasible.
5. Compare custom and TRL loss values on a controlled batch after aligning tokenisation, masks, reduction, and reference log probabilities. Then compare held-out preference/task metrics and generated outputs.

**Deliverable:** DPOTrainer config/run, controlled-batch loss comparison, trained adapter/checkpoint, and paired evaluation report.
