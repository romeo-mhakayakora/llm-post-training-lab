# Foundations and setup — complete before Week 1

This preparation module establishes the language-model, data, PyTorch and experiment concepts used in every later week.

## Resources
- [PyTorch tutorials](https://pytorch.org/tutorials/)
- [Transformers documentation](https://huggingface.co/docs/transformers/index)
- [Datasets documentation](https://huggingface.co/docs/datasets/index)
- [Google Colab](https://colab.research.google.com/)

## Theory to understand
- What pretraining learns and what post-training changes.
- Tokens, token IDs, vocabulary, logits, softmax and next-token prediction.
- Decoder-only causal language models and why position t predicts token t+1.
- Examples, batches, sequences, labels and attention masks.
- Train, validation and test splits; leakage, duplicates and reproducibility.
- Parameters, gradients, optimisers, learning rates, batches, epochs and checkpoints.

## Manual work
1. Tokenise a short sentence and write its token IDs.
2. Draw the input sequence and its one-token-shifted labels.
3. Given three logits, calculate softmax probabilities and negative log-likelihood.
4. Identify padding positions and explain why their labels must not contribute to loss.
5. Calculate optimisation steps from dataset size, batch size and epochs.

## Implementation tasks
1. Create a Python environment and install the repository requirements.
2. Run CPU-only PyTorch tensor, forward-pass, backward-pass and optimiser-step tests.
3. Load a small tokenizer and inspect tokenisation, special tokens and chat-template output.
4. Inspect a tiny dataset sample; document columns, licence and quality issues.
5. Create deterministic train/validation splits and record the seed and sample counts.
6. Write a minimal training script that logs loss and saves/reloads a checkpoint.

## Experiments
- Overfit a tiny synthetic dataset to verify the training loop.
- Change the learning rate and observe convergence or instability.
- Compare token counts for differently formatted conversations.

## Deliverable
Working environment, foundations notebook, tokenisation examples, causal-LM loss exercise, tiny training script and setup report.

## Compute allocation
Laptop: all foundations work, CPU smoke tests, tokenisation and data inspection. Colab is not required.

## Completion standard
Do not begin Week 1 until you can explain the forward pass, shifted labels, masked loss, backward pass and optimiser update in your own words.

## Part B — TRL workflow assignment

1. Install the course-pinned compatible versions of `trl`, `transformers`, `accelerate`, and `peft`; record their versions and the Python/PyTorch runtime.
2. Read the current TRL quickstart and inspect the minimal trainer example. Identify the dataset, tokenizer/processing class, model, training arguments, trainer, and call that starts training.
3. Trace one example through formatting/tokenisation, batching, forward pass, loss, backward pass, optimiser step, and checkpoint save.
4. Run a tiny smoke experiment only to validate the framework setup. Do not count it as a method-week model-training result.
5. Write a short comparison of what the trainer handles versus what you implemented manually in this foundations module.

**Deliverable:** environment/version record, annotated trainer-flow diagram or notes, and a successful minimal smoke run.
