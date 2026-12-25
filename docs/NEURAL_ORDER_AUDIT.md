# Order audit v0.4.7.0
Tested commit e18329db5b1c919a03aa81738908d552088b6afa; run 51806831851.
44 tests passed per OS. Order benchmark: learned 3/12, sinusoidal 3/12, position-free 6/12. Neither exceeds order-blind ceiling 0.5. No architecture accepted.
The benchmark also introduces unseen prefix token 3 and unseen lengths, so it does not isolate order sensitivity. Next experiment must include trained prefix tokens and matched-length order pairs as separate controls.
Candidate: rotary position encoding on Q and K within each attention head, even head width, unchanged causal mask and shared initialization. Test norm preservation, relative dot product identity, gradients and causal isolation. Compare paired seeds; use development data only, reserve fresh final evaluation.
Mobile target: ARM64 scalar reference first, later optimized Rust inference and quantization; actual phone RAM and throughput must be measured. No production scaling or new corpus admission.
