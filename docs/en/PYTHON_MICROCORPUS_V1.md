# First authorized Python microcorpus v1 — 2026-12-25

Master 4 / N3. The owner replied “Next stage” after the request for one-time approval of this exact course; interpreted as permission to prepare this original course, not blanket permission for private conversations, third-party materials or future courses. Content and privacy review was conducted by the assistant on the original lessons; not a legal opinion on third-party licenses.

- Course python-foundations-v1, SHA-256 `53de8b85debd5be97d0c423f138cb20864eaaa6a6ad41569e3c0d35f8d394eac`.
- New helper `build_course_dataset` in existing programming_curriculum.py requires three explicit attestations and pinned course/holdout SHA. It verifies references, creates an isolated temporary DialogueCorpus, stages original examples only, performs explicit review and authorization with LicenseRef-Owner-Training-Grant, and uses existing Dataset Factory. Two exports of the same snapshot matched byte for byte. It does not read or modify the live database.
- Actual result: 20 authorized examples, train 16 / validation 2 / test 2, zero duplicates, all 63 checks of 20 references passed.
- Dataset SHA-256 `9f298f0374cbbb6ece0ccdf39321fd8ac6c3aeb7ea3caf9267b0cdb3115f1948`. Archive JARVIS_PYTHON_MICROCORPUS_V1.zip (6888 bytes) saved in private project Library, not GitHub; archive SHA-256 `8dcf16435bbe98c66625e5f89b097e3de0d808dc930933c7af09b894c2db94b8`. Five files: train, validation, test, provenance JSONL and manifest.json. Checksums and ZIP contents verified.
- Separate private holdout: 10 reference answers rechecked, no exact normalized overlap with course prompts/answers. SHA-256 `d48f82c58b9669270bf687eb2a9cc765b8e2f9a3767ef2eee9d29bae6a212a08`. Excluded from export. Exact overlap checks do not prove absence of all semantic overlap.
- This is a tiny original pilot, not a full language corpus or proof of JARVIS programming ability. Real Qwen/JARVIS baseline unavailable in current environment; no weight training. N3/Master 4 not finally accepted. N0/N1/N2 also unaccepted. Laptop and VPS untouched, no spending.

Single next action: measure baseline on an actual available model using the independent holdout without training or revealing its answers to the model. If the device is unavailable, record blocker, do not claim a baseline.
