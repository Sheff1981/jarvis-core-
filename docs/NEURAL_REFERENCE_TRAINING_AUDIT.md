# Neural reference training audit v0.4.6.1

Date: 2026-12-25
Validated commit: 1a968279cc4f6742244d6b881096f62f42406cd8
GitHub Actions run: 51793586057
Ubuntu and Windows: 35 tests each, all passed.
Python CI 1551 and Science corpus validation 14 also succeeded.

Experiment: vocab=4, layers=1, default width=4, seed=42, sequence=[0,1,2,3], 60 steps.
Both job logs report:
- parameters: 320
- initial_loss: 1.329610606687715
- final_loss: 0.037590470015868085
- training_accuracy: 1.0 (three training targets)

Acceptance: reference mathematical training smoke test passed.
Not evidence of language understanding, generalization, or billion-parameter scalability.
Checkpoint tests cover the small dense network, not the language model.
No new corpus admission or production weight training.
Next: independent synthetic held-out sequence benchmark with multiple seeds and baseline comparison.
