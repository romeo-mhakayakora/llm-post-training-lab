# Week 06 — Direct Preference Optimisation

Follow the Week 06 roadmap in [ROADMAP.md](../ROADMAP.md).

## Practical checklist
- [ ] Load the Week 01 SFT policy as the initial policy.
- [ ] Prepare chosen/rejected pairs and inspect them.
- [ ] Compute chosen/rejected sequence log probabilities.
- [ ] Freeze and evaluate the reference policy.
- [ ] Implement DPO loss manually.
- [ ] Unit-test masks, reference gradients, preference sign, and beta.
- [ ] Run a small UltraFeedback Binarized experiment.
- [ ] Compare beta values and evaluate on held-out prompts.

Keep a fixed test set and avoid tuning beta against it.
