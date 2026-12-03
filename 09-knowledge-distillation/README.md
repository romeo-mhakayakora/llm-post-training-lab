# Week 9 — Knowledge distillation

## Resources
- [Stanford MS&E 319 — Lecture 13](https://web.stanford.edu/class/msande319/)
- [Yale CPSC 4880 schedule](https://nlp.cs.yale.edu/cpsc4880/schedule/)
- [GKD: On-Policy Distillation of Language Models](https://arxiv.org/abs/2306.13649)
- [MiniLLM](https://arxiv.org/abs/2306.08543)
- [SmolLM2-360M teacher](https://huggingface.co/HuggingFaceTB/SmolLM2-360M)
- [SmolLM2-135M student](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)

## Theory to understand
- Teacher/student setup, hard targets and soft targets.
- Temperature scaling, probability distributions and KL divergence.
- Logit-level distillation versus sequence-level distillation.
- On-policy and off-policy distillation; why student-generated states can matter.
- Self-distillation and trade-offs between student capacity, data quality and teacher cost.
- Tokenizer/vocabulary compatibility and why direct logit comparison requires aligned token spaces.

## Manual work
1. Calculate softmax probabilities at multiple temperatures for a toy logit vector.
2. Calculate KL divergence for two small probability distributions.
3. Derive the temperature-scaled distillation objective and explain the T-squared factor.
4. Compare hard-label cross-entropy with soft-target distillation.
5. Explain why a teacher's probability distribution contains information beyond its most likely token.

## Implementation tasks
1. Select a compatible teacher/student pair; begin with SmolLM2-360M and SmolLM2-135M after checking model cards.
2. Create a small fixed prompt set and generate teacher responses. Save prompts, responses, decoding parameters and model revision.
3. Quality-check examples and remove malformed, irrelevant or low-quality outputs.
4. Implement sequence-level distillation first by training the student on teacher-generated responses.
5. Train the student on a small subset and compare it with an ordinary supervised baseline.
6. Extension: implement logit-based distillation only where teacher/student vocabularies and token positions are compatible.
7. Save the student checkpoint and evaluate on prompts not used to generate training responses.

## Experiments
- Compare student trained on teacher responses with a student trained on ordinary labels.
- Vary temperature and inspect output distributions.
- Compare teacher/student on task accuracy, response quality, length and generation cost.
- Record cases where the student copies teacher errors or loses useful behaviour.

## Deliverable
Teacher/student distillation notebook, prompt/response generation script, trained student checkpoint, evaluation and analysis of quality-versus-compute trade-offs.

## Compute allocation
Laptop: distribution/loss tests, prompt inspection and small evaluation. Colab: teacher generation and student training if required. Cache only the selected subset and avoid generating a large synthetic corpus.

## Part B — TRL comparison for distillation

1. Complete custom hard-target SFT distillation and, if feasible, soft-target/logit distillation first.
2. Inspect the installed TRL docs for a distillation trainer that supports the exact teacher/student architecture, tokenizer compatibility, and objective. Do not assume the class/API exists in every release.
3. If compatible, run a small teacher/student experiment and align data, model revisions, temperature, masking, and evaluation with Part A.
4. If no compatible trainer exists, use TRL `SFTTrainer` on the same hard teacher-generated demonstrations as a framework baseline. Clearly state that this is hard-target SFT, not soft-logit distillation.
5. Compare student performance, teacher gap, runtime, and objective differences.

**Deliverable:** versioned support check, framework run where compatible (or clearly labelled SFT baseline), and teacher/student comparison.
