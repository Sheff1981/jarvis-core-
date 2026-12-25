# Generalization audit v0.4.6.3
Validated commit: 0269b2416f1c89069017c2fb2806d3d81cc61c95
Actions run: 51797196984
35 unit tests passed on each OS. Benchmark accepted=false on both.
Ubuntu results (Windows agrees within floating point tolerance):
seed 42: accuracy .375, loss 2.4088373813079857
seed 43: accuracy .625, loss 1.4843426613461794
seed 44: accuracy .625, loss 1.9635480744789824
Mean accuracy 13/24. All fail the preregistered .75 accuracy and log(4) loss gate.
CI success only means execution succeeded; it does not imply benchmark acceptance.
Hypothesis: learned absolute position vectors at unseen positions remain untrained.
Next: controlled comparison with fixed sinusoidal positions, unchanged seeds and training data. Existing test becomes development benchmark; reserve a fresh final holdout before further tuning.
No scaling acceptance, no production weights, no corpus admission.
