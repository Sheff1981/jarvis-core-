# Rotary audit v0.4.7.3
Commit dbd4721ea208b1d76d4206b0c67bdebc26d0fcca, CI 51807539741.
Ubuntu: 53 tests passed. Windows pending at observation.
Matched/long correct counts: learned 12/12,4/6; sinusoidal 10/12,3/6; position-free 6/12,3/6; rotary 11/12,5/6.
Rotary per seed matched/long: 42 3/4,2/2; 43 4/4,1/2; 44 4/4,2/2.
No production acceptance. Small synthetic development sets, repeated targets across seeds, no natural language evidence.
Next: paired depth comparison of one versus two rotary blocks, seeds 101,202,303, fixed 240 updates, same development data, report per seed and parameter counts. Require all seeds >=75% matched and 100% long with loss below ln(4) on each partition before fresh independent evaluation. Do not tune on final holdout. No billion-scale training or corpus admission.
