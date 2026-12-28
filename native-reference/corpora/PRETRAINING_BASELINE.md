# Russian pretraining baseline

Use authorized Russian educational prose, not dialogue templates. Keep original provenance and exact normalized deduplication. No author or viewpoint exclusions. Start with the existing native Rust library-pretrain engine, seed 42, 512-token target vocabulary, context 64, batch 4. Respect 64 KiB document, 2 MiB corpus and 1 MiB tokenizer-training limits. Select documents before evaluating the model; never move held-out documents to training to improve scores.

## Experiment

1. Acquire and review actual documents; keep source and document-specific license evidence.
2. Import through library-acquire and library-import-acquired. Audit the corpus and verify all three splits are nonempty.
3. Run library-pretrain DOCS META NEW_DIR 1, record wall time, peak RSS, token count, initial and final train/validation/test loss and checkpoint identity. Use independent held-out text; report missing measurements explicitly.
4. Compare against initialization and a simple token-frequency baseline. Report overfitting, generated UTF-8 validity and samples without claiming general intelligence.
5. Scale only after measured resource use and validation improvement. Do not publish a checkpoint as a successful language model merely because the training loop completed.

The first run is a pilot, not a billion-parameter training claim. No paid compute is required by this protocol. Actual runtime depends on available hardware. The existing engine's limits remain unchanged.
