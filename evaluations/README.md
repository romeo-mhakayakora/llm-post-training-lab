# Evaluation

Evaluation is part of the experiment, not an afterthought.

## Minimum evaluation layers
1. **Objective metrics:** validation loss, pairwise accuracy, exact match, task success.
2. **Behavioural metrics:** instruction adherence, format validity, tool/action correctness, step count.
3. **Robustness:** held-out prompts, held-out environment variants, malformed inputs, tool failures.
4. **Qualitative analysis:** representative successes, failures, and regressions.
5. **Integrity checks:** data leakage, reward hacking, verifier false positives, judge bias.

## Rules
- Freeze test sets before model selection.
- Never tune prompts, rewards, or hyperparameters on the final test set.
- Report denominators and sample counts with every percentage.
- Compare against a baseline.
- Keep raw predictions/trajectory IDs so results can be audited.
