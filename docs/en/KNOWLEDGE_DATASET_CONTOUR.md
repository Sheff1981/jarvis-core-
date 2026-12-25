# Master 4 / N2–N3 — knowledge and corpus preparation

## Audit
Existing sources, without new databases:
- Projects, FactStore and Brain: project state, explicit facts, keyed records, tasks and lessons. Project UUID is distinct from name.
- ConversationStore, ConversationMemory, DialogueMemory and PrivateSessionJournal: history and private sessions, not training data.
- LearningJournal, learning_docs and learning_evidence: documents, source checks and candidates; provenance is not factual verification.
- Academy: separate study materials and progress, not automatic training input.
- DialogueCorpus, dialogue_export and dialogue_benchmark: curated dialogue review store, legacy export and public smoke cases. License, splits and leakage checks were absent.

## Implementation
1. Additive FactStore/Brain migrations preserve old rows with unknown provenance. New facts record local_record or explicit_user_command (not speaker authentication). Duplicate FactStore records retain original provenance. Brain supports confirmed key deletion.
2. KnowledgeAccess in existing knowledge_search reads both tables without copying or writing. A registered project name resolves to UUID; ambiguity is blocked. History, private journal and corpus are excluded. Documents use an explicitly configured existing local learning DB; URL and declared SHA-256 are checked, legacy missing hashes labeled. Results are not independently verified truth, injected into prompts or sent to the LLM.
3. Assistant, text and voice entrypoints support explicit project knowledge and document lookup commands. The latter requires a separate existing learning DB, with no network access.
4. DialogueCorpus adds training permission, provenance catalog reference, document/session group, acquisition date and reviewer pseudonym. Legacy approval does not grant training rights. Explicit consent, content review, rights and privacy attestation required; heuristic screens obvious secrets, contacts, numbers and role markers. Confirmed revocation and deletion supported.
5. Dataset Factory selects only existing authorized dialogues, rechecks digest and metadata, deduplicates normalized exact pairs, rejects conflicting answers and public dialogue_benchmark overlap. Connected source, group and normalized text stay in one train/validation/test split. At least three independent groups required. Ratios are approximate by group, not row.
6. A new exclusive version directory contains three JSONL files, provenance.jsonl and manifest.json with counts, hashes and dataset ID. Re-exporting the same snapshot is reproducible; verify_dataset checks exact contents against a trusted digest. Legacy export_jsonl remains a reviewed preview, NOT accepted training input; CLI defaults to strict export. Offline server rehearsal profile now includes corpus and lookup modules.
7. Actual datasets must stay outside the repository. .gitignore reduces accidental commits, not a substitute for access control.

## Limits and acceptance
Tested on synthetic SQLite data. No live collection/catalog of external dictionary licenses, legal verification, manual review of real corpus or guarantee of full anonymization. Metadata is trusted operator attestation, not automatic rights verification. Grouping catches exact normalized matches and declared groups, not semantic paraphrases. The public benchmark is not a hidden holdout. No target-model baseline. Revocation excludes future exports; previously copied versions require separate deletion. Existing Academy, history and learning evidence are not imported automatically. Live N0/N1/N2/N3 and Master 4 remain unaccepted; no weight training. Next action: build and manually accept a first permitted microcorpus and independent holdout without private conversations.
