# JARVIS 1B GPU gate — experimental
The existing Rust reference remains the authority for tensor names, shapes, vocabulary and adjacent-pair RoPE. The 1B layout already existed as metadata. This isolated accelerator crate adapts its vocabulary from 32000 to the existing native 32768-token Russian vocabulary without altering any older profile. It is not a migration of 135M weights.

Profile: 20 layers, width 2048, 16 full attention heads, FF 4608, independent embedding and output projection, RMSNorm, SwiGLU, causal RoPE. 1,036,077,056 parameters. No external pretrained weights. No external language model. GPU operators/autograd are delegated to LibTorch through Rust tch. Python is used only to install/discover the matching native library; it does not implement the neural model.

This initial gate performs one full FP32 forward/backward/SGD update on a real corpus window and reports a separate held-out window loss. It does NOT claim completed 1B training, an accepted model, meaningful evaluation, sustained throughput, AdamW, mixed precision, checkpoint/resume, or mobile deployment. Smoke outputs must NOT be archived as accepted weights. No CPU fallback for the full model. A full trainer, optimizer memory policy, corpus cursor, atomic checkpoints, parity/retention gates and GPU benchmark must be implemented and validated before starting a sustained campaign.

Memory floor: 4,144,308,224 B FP32 parameters; 8,288,616,448 B weights + gradients; 16,577,232,896 B with two FP32 AdamW moments, before activations and allocator. T4 is a candidate for a one-step SGD probe, not full FP32 AdamW. Free quota and GPU availability are not guaranteed.

## Build and test on a Linux GPU runtime
Requires Rust, C++ compiler, Python environment with PyTorch 2.5.1 (CUDA build for GPU; CPU build for test), and enough free memory. tch 0.18.1 pairs with LibTorch 2.5.1. Do not bypass its version check. Source:
https://docs.rs/crate/tch/0.18.1

```bash
export LIBTORCH_USE_PYTORCH=1
export LD_LIBRARY_PATH="$(python -c 'import torch,pathlib; print(pathlib.Path(torch.__file__).parent/"lib")'):${LD_LIBRARY_PATH:-}"
cargo test --release --manifest-path native-accelerator/Cargo.toml
cargo run --release --manifest-path native-accelerator/Cargo.toml -- plan
```

With a verified native vocab.jrvbpe from the 135M archive and the existing verified train.jrvtext/validation.jrvtext from jarvis-data (download and checksum-check on the GPU VM, not the phone):

```bash
nvidia-smi
cargo run --release --manifest-path native-accelerator/Cargo.toml -- \
  gpu-smoke /path/to/vocab.jrvbpe /path/to/train.jrvtext /path/to/validation.jrvtext
```

The CPU tests include actual logits comparison with the existing reference on a small layout, causality, full gradient presence, a deterministic training-loss regression check and corpus framing. The GPU test must be run independently on real hardware. Do not run full-model training on GitHub Actions. No active 135M jobs, checkpoints or main branch are changed by this experiment.
