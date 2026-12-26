# Knowledge acquisition protocol

External acquisition is separate from training. No source is approved merely by appearing in SOURCE_REGISTRY.tsv.

1. Review source terms, document-specific licenses, attribution, and permitted automated access. Record evidence and review date before approval.
2. Acquire only authorized files into a staging directory outside Git. Bound download size and time; reject unexpected redirects, archive traversal, and decompression beyond configured limits.
3. Record exact document URL, retrieval date, author, license, source registry ID, and SHA-256 of original bytes. Registry URL is not a substitute for document URL.
4. Extract UTF-8 text with bounded resources. Preserve original bytes separately. Reject unsupported formats rather than guessing.
5. Normalize and assess text quality; detect exact and near duplicates before dataset splitting. Keep rejected material outside training.
6. Import through reviewed ingestion, audit manifests and document hashes, then generate versioned tokenizer and dataset artifacts.
7. Evaluate held-out contamination and record dataset lineage before pretraining.

Initial target: authorized local UTF-8 files on Termux. Network acquisition, archive extraction, document-level license binding and scalable near-duplicate indexing are not yet implemented. Do not mark the contour complete until integration tests and target-device checks pass.
