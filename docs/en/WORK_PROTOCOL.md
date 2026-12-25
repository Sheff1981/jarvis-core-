# JARVIS CORE — mandatory development protocol
Effective: 2026-10-16. Working branch: feature/dialogue-project-memory. Do not change main.

## Single source of progress
Before working, read docs/JARVIS_ROADMAP.md, docs/en/CURRENT_STATUS.md and the latest entry in docs/en/DAILY_LOG.md. Russian mirrors are in docs/ru/. Verified commits, test results and observed runtime behavior override documentation claims.

## One active stage
Work on one task at a time. Queue new ideas without changing scope. Switch only after explicit owner approval. Close a stage only after acceptance criteria, CI and required laptop/server verification.

## At the end of every work session
Update CURRENT_STATUS and DAILY_LOG in both languages. Record date, time and timezone if known, completed changes, commit SHAs, tests and outcomes, blockers, exact stopping point and one next action. Never invent times, tests or achievements. Label unverified items as such. Do not commit secrets or private data.

## Synchronization
GitHub holds source and documentation, not live SQLite memory or secrets. Update laptop/server only after tests with backups and rollback. Do not install into D:\\JARVIS without separate approval.

## Training
Collecting data and dictionaries is not model-weight training. LoRA/QLoRA is a later separate stage requiring approved data, baselines, rented GPU, evaluation and rollback.

## Deployment method (owner decision, 2026-10-16)
Do not build a JARVIS EXE installer. Install, update, run and diagnose JARVIS via PowerShell, using the existing GitHub repository as the source. Required third-party executables (such as piper.exe) remain allowed; this does not authorize a JARVIS EXE installer. Back up before updating and preserve rollback. Test directory: D:\\JARVIS-test. Do not issue installation commands until the owner says “Выгружаем”.

## Full automated test coverage (2026-12-20)
`python -m unittest discover -v` must include both root tests and the `tests/` package (including its `__init__.py`). Verify actual test counts in both job logs, not just the green status; current reference count is 535. Explain any decrease. CI uses UTF-8 for Russian-language output (PYTHONUTF8=1, PYTHONIOENCODING=utf-8). Never disable tests for a green badge. When the VPS is unpaid/unavailable, explicitly approved offline preparation using fixtures is allowed; do not treat it as a live audit/deployment or initiate spending.

## N1 (2026-12-25)
Regression reference: 555 tests. Audit and SQLite snapshots only on authorized local data; do not commit configs/secrets/snapshots. Live acceptance is separate.

## N1 — delivery (2026-12-25)
Regression reference: 565 tests. Exact SHA, trusted manifest hash, separate data and isolated rehearsal only. Do not equate syntax checks with service execution or CI with device acceptance.

## Master 4 / N2–N3 (2026-12-25)
Regression reference: 579 tests. Explicitly permitted operator-reviewed data only, separated groups and trusted manifest; do not transfer private data, keep exports outside Git. Synthetic CI does not replace real corpus acceptance or baseline.

## Python Academy (2026-12-25)
Regression reference: 583 tests. Keep reference solutions, private holdout and model results separate. Explicit rights and review are required; do not execute untrusted model code with PythonPracticeRunner.

## First microcorpus (2026-12-25)
Regression reference: 585 tests. Permission is pinned to exact course only; temporary DB, private archive and independent holdout. Verify hashes; never equate reference checks with model baseline.

## Mathematics Core / N4 (2026-12-25)
Regression reference: 594 tests. Calculator testing is not model training. Never promote a candidate without independent improvement; do not publish private weights or treat CRC verification as tensor recovery.


## N3 v0.3.2 — 2026-12-25
Regression reference 607 tests. Rebuild in isolation with python -m jarvis.native_dataset SOURCE TRUSTED_SHA NEW_DIR. Verify current grants including revocations and source manifest SHA. Fit BPE on train only, pilot training text capped at 256 KiB. Explicitly set vocab_size=4096 in Jarvis1B. User, assistant, end and padding use IDs 4092–4095. Exclude unused IDs from generation. answer_start is zero-based before label shifting. Export is reversible and private. Preview exercises have no automatic authorization.
