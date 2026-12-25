# N3 unified corpus gate

Status: design only; no new admission or training.
Base: 980271941125e74208ffae421e3b87d08b3cc58b (CI 1532 success).

- Preserve the existing grant for 320 records and quarantine the original 80 holdout records.
- Keep 40 concept and 96 reasoning candidates review-only until exact artifacts, hashes and scoped owner approval are verified.
- Review every explanation, not merely final arithmetic. Reject ambiguous questions and nonunique answers unless all valid answers are represented.
- Assign global family identifiers across corpus versions; keep translations, paraphrases and parameter variants in one partition. Reject any family crossing an existing holdout boundary.
- Require normalized prompt and answer overlap reports and manual semantic review. Exact deduplication alone is insufficient.
- Produce deterministic manifests with source digest, record digest, family, language, review status, grant ID and partition. Fail closed on missing fields or mismatched digests.
- Fit BPE on admitted train partition only; report coverage, fertility and round-trip integrity on validation without fitting on it.
- Acceptance tests: missing grant, revoked grant, altered digest, bilingual split leakage, cross-version family leakage, holdout exclusion, deterministic manifests, tokenizer round trip.
- Do not publish private data or train weights at this gate. A 456-record upper bound is an infrastructure pilot, not a production training corpus for 1B parameters.
- Rollback: revert this design commit; no data mutation is authorized by this document.
