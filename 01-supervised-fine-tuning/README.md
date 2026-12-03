# Week 1 — Supervised Fine-Tuning (SFT)

## Resources
- [Stanford MS&E 319 — Lecture 11](https://web.stanford.edu/class/msande319/)
- [DeepLearning.AI — Post-training of LLMs](https://www.deeplearning.ai/courses/post-training-of-llms)
- [Capybara dataset](https://huggingface.co/datasets/trl-lib/Capybara)
- [Qwen2.5-0.5B Base](https://huggingface.co/Qwen/Qwen2.5-0.5B)

## Theory to understand
- Pretraining versus post-training; what instruction tuning changes and does not change.
- Instruction examples, conversation roles and chat-template formatting.
- Causal language modelling, next-token prediction and teacher forcing.
- Cross-entropy, shifted labels, padding, attention masks and loss masking.
- Training loss versus validation loss, overfitting and qualitative evaluation.
- Why response-only loss masking may be useful for prompt/response training.

## Manual work
1. Write a short token sequence and its one-position-shifted target labels.
2. For toy logits, calculate softmax, target probability and cross-entropy by hand.
3. Calculate mean loss when a padding token is correctly excluded.
4. Explain the difference between attention masks and loss masks.
5. Explain teacher forcing and why target tokens are known during training.

## Implementation tasks
1. Inspect the Capybara dataset card, licence, schema and examples. Start around 1,000 training examples with small validation/test splits.
2. Record the split seed, remove exact duplicates and inspect malformed or low-quality conversations.
3. Load the Qwen tokenizer and apply its chat template. Compare raw text, formatted text and token IDs.
4. Inspect truncation and padding. Handle prompt, response, end-of-turn and padding tokens intentionally.
5. Implement causal-LM loss explicitly in PyTorch using shifted logits/labels and ignored label positions.
6. Write a minimal training loop with forward pass, loss, backward pass, optimiser step, validation and checkpoint saving.
7. Run a tiny overfit test on a handful of examples before using a GPU.
8. Fine-tune Qwen2.5-0.5B Base on Colab. Save configuration, logs and checkpoints.

## Experiments
- Compare a few learning rates and sequence lengths.
- Compare one versus two epochs while changing one major variable at a time.
- Compare prompt-inclusive loss with response-only loss if the data format supports it.
- Evaluate a fixed held-out prompt set and compare base-model and SFT responses.
- Inspect improved and degraded examples; do not rely on loss alone.

## Deliverable
Reproducible SFT notebook, data-preparation script, explicit loss implementation, saved checkpoint, loss curves, fixed-prompt base-versus-SFT comparison and concise technical report.

## Compute allocation
Laptop: dataset inspection, splits, tokenisation, loss unit tests and tiny overfit test. Colab: GPU-backed 0.5B training, subject to actual VRAM. Use short sequences, small micro-batches, gradient accumulation and resumable checkpoints.
