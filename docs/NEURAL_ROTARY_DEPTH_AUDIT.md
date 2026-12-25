# Depth audit v0.4.7.6
Commit 4c8b300d03a5554c0dc900bceb8061df865dc4b3, run 51808085575.
Ubuntu and Windows each passed 57 unit tests. Both depth gates false.
Depth 1 (288 parameters): matched 10/12, long 5/6.
Depth 2 (532 parameters): matched 12/12, long 5/6.
Both pass 2/3 seeds; seed 202 fails long for both. CI success is execution success, not architecture acceptance.
Retain depth 2 as provisional development candidate only; depth 1 remains baseline. Next bounded width/depth scaling and resource measurement, with fresh evaluation reserved. No production acceptance, no corpus admission, no billion-scale training. Repeated synthetic examples are not independent language evidence.
