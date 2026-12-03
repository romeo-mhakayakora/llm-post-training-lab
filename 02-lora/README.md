# Week 2 — LoRA and parameter-efficient fine-tuning

## Resources
- [Stanford MS&E 319 — Lecture 11](https://web.stanford.edu/class/msande319/)
- [LoRA paper](https://arxiv.org/abs/2106.09685)
- [Hugging Face PEFT documentation](https://huggingface.co/docs/peft/index)
- [Qwen2.5-0.5B Base](https://huggingface.co/Qwen/Qwen2.5-0.5B)
- [Qwen2.5-1.5B Base](https://huggingface.co/Qwen/Qwen2.5-1.5B)

## Theory to understand
- Full fine-tuning versus parameter-efficient fine-tuning.
- Why a weight update can be approximated by a low-rank matrix product.
- Frozen base weights, trainable adapter matrices, rank and scaling factor.
- LoRA initialisation and insertion into transformer linear layers.
- Target modules, adapter checkpoints, merging and adapter/model size.
- Why LoRA reduces trainable parameters but does not eliminate activation or optimiser memory costs.

## Manual work
1. Derive W' = W + (alpha/r)BA and define every matrix dimension.
2. For a small matrix, count full fine-tuning parameters and LoRA parameters.
3. Calculate trainable parameter counts for ranks 2, 4, 8 and 16.
4. Explain why one adapter matrix can be initialised to zero so initial output matches the base layer.
5. Identify which tensors receive gradients and why base weights remain frozen.

## Implementation tasks
1. Implement a LoRALinear PyTorch module without PEFT.
2. Unit-test output shapes, initial equivalence, adapter gradient flow and frozen base weights.
3. Test on a tiny network before loading a transformer.
4. Inspect Qwen module names, choose projection targets and record them.
5. Fine-tune the Week 1 model with PEFT/LoRA using the same data split and evaluation prompts.
6. Save adapter weights/configuration, reload them and verify outputs match.
7. Document how to merge an adapter or keep it separate.

## Experiments
- Compare ranks 2, 4, 8 and 16; record trainable parameters, time, memory and validation behaviour.
- Compare at least two target-module configurations if resources permit.
- Compare against a tiny full-fine-tuning run only if memory permits.
- Attempt a 1.5B LoRA/QLoRA scaling run on Colab only after checking allocated GPU and VRAM.

## Deliverable
Manual LoRA module with tests, PEFT notebook, adapter checkpoint, reload verification and resource/quality comparison. Include rank, target modules, trainable parameters, peak memory and evaluation results.

## Compute allocation
Laptop: matrix derivations, parameter counts and manual layer tests. Colab: model-level LoRA/QLoRA. Do not plan full 1.5B fine-tuning on the laptop.

## Part B — TRL + PEFT assignment: LoRA SFT

1. Keep your custom LoRA layer and tests as Part A; do not replace them with PEFT.
2. Configure PEFT `LoraConfig` with an explicit rank, alpha, dropout, target-module list, and bias setting. Record the exact target modules discovered in the selected model.
3. Run TRL `SFTTrainer` with the PEFT configuration on the same SFT data and starting checkpoint used for the custom LoRA experiment.
4. Verify which parameters are trainable, count them, and confirm the base weights remain frozen.
5. Compare adapter parameter count, training behaviour, held-out outputs, runtime, and memory against your custom LoRA integration.

**Deliverable:** PEFT config and trained adapter, trainable-parameter report, and custom-LoRA-versus-PEFT comparison.
