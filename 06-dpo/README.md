# Week 6 — Direct Preference Optimisation (DPO)

## Resources
- [Stanford MS&E 319 — Lecture 12](https://web.stanford.edu/class/msande319/)
- [DeepLearning.AI — Post-training of LLMs](https://www.deeplearning.ai/courses/post-training-of-llms)
- [DPO paper](https://arxiv.org/abs/2305.18290)
- [UltraFeedback Binarized dataset](https://huggingface.co/datasets/trl-lib/ultrafeedback_binarized)

## Theory to understand
- Why DPO was introduced and how it relates to KL-constrained reward optimisation.
- Policy and reference models; chosen/rejected sequence log-probabilities.
- DPO objective, beta parameter and preference margin.
- How response masks determine which tokens contribute to sequence log-probability.
- Why the reference policy is fixed and how the starting SFT checkpoint matters.
- Common failure modes: incorrect masks, mismatched tokenisation, truncation and preference overfitting.

## Manual work
1. Derive the DPO objective from preference optimisation conceptually and algebraically.
2. Calculate chosen/rejected policy and reference log-probabilities for a toy example.
3. Calculate the policy-versus-reference log-ratio margin and DPO loss.
4. Explain how beta changes objective sensitivity.
5. Work through a case where the policy prefers the chosen answer and one where it prefers the rejected answer.
6. Explain why sequence log-probabilities must be reduced over response tokens, not prompt tokens.

## Implementation tasks
1. Inspect UltraFeedback Binarized card, licence, schema and examples. Begin with about 1,500 pairs.
2. Create fixed train/validation/test splits and inspect chosen/rejected formatting and quality.
3. Load the Week 1 SFT checkpoint as initial policy and keep a reference copy fixed.
4. Implement response-only sequence log-probability calculation with correct causal shifting and masking.
5. Implement DPO loss in PyTorch and test on synthetic logits before training.
6. Train Qwen2.5-0.5B from the SFT checkpoint using LoRA on Colab.
7. Save adapter/configuration; evaluate held-out preference pairs and a fixed prompt set.

## Experiments
- Compare beta values 0.05, 0.1, 0.2 and 0.5 as controlled trials.
- Track preference metrics, validation loss and qualitative response changes.
- Inspect whether outputs become overly terse, verbose or formulaic.
- Attempt 1.5B LoRA/QLoRA DPO on Colab only if memory permits.

## Deliverable
From-scratch DPO loss, tested sequence-log-probability implementation, training notebook, adapter checkpoint, fixed-prompt evaluation and beta ablation report.

## Compute allocation
Laptop: derivations, data inspection and log-probability/loss unit tests. Colab: model-level DPO. Use gradient accumulation and short sequence lengths where necessary.
