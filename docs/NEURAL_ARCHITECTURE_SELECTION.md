# Architecture selection v0.4.6.5
Commit tested: f542b011365d804a8fe5f3b737439c43a82eeb84
Actions run 51799276041: 35 unit tests passed per OS.
Development accuracy: learned positions 13/24, fixed sinusoidal 8/24.
Mean losses (Ubuntu): learned 1.9522427057083824, fixed 2.649217205846624.
Neither architecture meets acceptance gate. Retain learned model as reference only; reject fixed position candidate for this experiment, not universally.
Next controlled candidate: position-free model, identical initialization of shared parameters and training schedule, same development benchmark. Compare to both prior variants. Reserve fresh independent final evaluation before acceptance. No production scaling or corpus admission.
