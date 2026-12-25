# 2026-12-25 — N3 v0.3.5: concept review and multi-step corpus

CI #1530 succeeded. Reviewed exact v2 preview (SHA d25b63ae05e1ee47f64d97eaf6bdfda4b32803ca33017afd61f1915ffc84ffae): 40 records, 32 retained and 8 refined across 4 bilingual families. Assistant technical review, not independent expert certification. Added 96 RU/EN records (48 problems, 12 families) with reasoning steps and separate computational oracles: 48/48 reference results matched; five new local tests passed. No exact normalized overlap with prior previews; semantic independence unproven. All 136 candidates review-only; existing grants and holdouts unchanged. No new BPE or weight training. Data not published; main, laptop and VPS unchanged. Rollback: revert code commit and remove the separate candidate archive. Next action: explicit owner decision on admission of checked candidates, additional explanation review, and plan for a unified corpus and BPE.

---

# 2026-12-25 — N3 v0.3.4: isolated science-v1 admission

CI #1528 completed successfully. Owner approved the next step; scoped grant `owner-science-v1-train-2026-12-25` applied only to 320 original preview train records (SHA c8d05a4a3c22983679a23253db4bc2c6457e8803963d18145f570014b2dce1eb). Original 80 validation/test records remain ungranted. New isolated SQLite; Dataset Factory splits 240/40/40; BPE fit on train only, 799 tokens, max 8 tokens per train example (strong template effect, not production quality). Private data and weights are not published; main, laptop and VPS unchanged. Added 40 original bilingual conceptual seeds across 20 families, review-only. Six new local tests passed. Semantic independence unproven. Rollback: revert code commit; delete isolated dataset and copies if grant is revoked. Next action: independent review of 40 conceptual seeds and design more varied families for a unified corpus before training weights.

---

# JARVIS CORE — daily development log

## 2026-10-16 — time not recorded
**Task:** audit current status and establish a single development workflow.
**Verified:** key modules and documents on feature/dialogue-project-memory reviewed; HEAD 88fac0d7d76de5d1351f61bdc82cc46dc6f122f0; GitHub Actions #983 succeeded; branch 510 commits ahead of main.
**Findings:** overlapping memory components, unverified end-to-end voice behavior, unverified laptop–GitHub–server synchronization, no actual LoRA or custom-trained voice.
**Process update:** introduced Russian and English protocol, status and log. Documentation does not prove runtime functionality.
**Stopping point:** before wake-word → VoiceSession → Assistant → Ollama → Piper integration audit.
**Next action:** inspect this path and regression tests; do not add new subsystems.
**Real laptop testing:** not performed in this session.

**2026-10-16 addendum (time not recorded):** preserved “Привет, Джарвис” through VoiceSession (5211767); added regression test (7b2f428). GitHub Actions for latest commit not yet verified; real microphone test not performed. **Next:** confirm CI and run a laptop voice test.

**2026-10-16 — CI verification:** GitHub Actions run #1000 for commit a7a707c: Windows success, Ubuntu 24.04 success. The greeting fix passed automated tests. Microphone, Ollama and Piper have not been tested on the laptop. Next: physical voice test.

**2026-10-16 — N0 checkpoint:** bilingual acceptance protocols added (2adad7f, 66a72e7). GitHub Actions #1015 passed on Windows and Ubuntu 24.04. Physical laptop E2E has not been performed. Next: prepare and test code remotely, then run laptop acceptance after 20:00 when available.

**2026-10-16 — N0 greeting regression:** normalized “Привет, Джарвис” punctuation (f6c5ce6); added punctuation/case regression cases (efc099e). CI #1025 passed Windows and Ubuntu; both jobs of #1027 passed (workflow overall still in_progress when checked). Physical laptop E2E pending. No JARVIS EXE installer; PowerShell-only updates.

**2026-10-16 — N0 stabilization:** Added sleep/mute/stop, SQLite conversation restoration, microphone failure, and ten sequential dialogue tests. CI #1043 passed on Windows/Ubuntu. Broadened TTS exception handling (6c6403b), added Piper-failure next-response regression (2fefe03), CI #1047: both jobs passed. Added safe PowerShell update checklist (7fbc653), CI #1049: success. No physical laptop E2E was performed; N0 is NOT accepted. Next: upon explicit “Выгружаем”, back up and update the test installation, then complete the ten-point acceptance protocol.

**2026-10-16 — N0 / queue and dialogue continuation:** CI #1058 (65af004) passed on Windows/Ubuntu, microphone errors are retained during queue cleanup; CI #1060 (f207035) both jobs passed, speech during reply is discarded; CI #1062 (16392c9) passed, busy gate clears; CI #1066 (8bb705d) passed, a follow-up utterance without another wake word is processed. Physical end-to-end testing has not occurred. Next: after “Выгружаем”, back up, update, and perform N0 laptop acceptance.

**2026-10-16 — N0 / batched VAD stabilization:** Implemented opt-in diagnostic pipeline EnergyVAD → AudioFrameBuffer → SpeechActivityTracker → VADStream. VoiceInput has --vad-diagnostics counters and fail-open handling for detector creation, reset and frame processing failures. Vosk still receives unfiltered PCM. Regression tests cover VAD crashes, streaming and recovery. CI #1122 passed Windows/Ubuntu; latest batch CI needs confirmation. This is **not** neural VAD, barge-in or physical N0 acceptance. Do not update the laptop until the owner says “Выгружаем”.


## 2026-10-16 — Memory Core
Added durable project checkpoints to existing SQLite (471084f) and regression tests (756631d). CI and target-environment recovery have not been confirmed. Schema extension is non-destructive; private journal unchanged. Next action: verify CI and Dialogue integration.


## 2026-10-16 — Memory Core continuation
Integrated Dialogue (ccf7cf7), restart tests (55a8d74), CI #1331 success. Added SQLite backup (511eb58), shared-database restore test (4fca822). Final CI unconfirmed. Main branch and laptop unchanged.


## 2026-10-16 — Memory Core, decision log and idea queue
Added project_decisions and project_ideas to existing SQLite (a03f630), restart, project-isolation and active-task preservation tests (96489e2). CI for new commits awaits confirmation. Next: export/deletion and final acceptance.


## 2026-10-16 — Stage 03: export and deletion
Implemented JSON project export and explicitly confirmed transactional deletion (ae13729); isolation and shared-history regression test (b6504d6). Latest CI not yet confirmed. Durable checkpoint acceptance gate awaits final CI and migration recovery verification.


## 2026-10-16 — Stage 03 documentation reconciliation
CI #1357: Windows and Ubuntu success (b7d2ecf). CURRENT_STATUS RU/EN reconciled with evidence, limitations and acceptance state. Documentation is reconciled; Stage 03 remains open pending voice idea-queue integration, disaster recovery validation and owner acceptance. No native trained weights claimed.


## 2026-10-16 — Dialogue access to deferred ideas
Dialogue supports Russian commands to defer/list ideas and record decisions without modifying the active next step (bcdd927). Restart and missing-project regression tests added (df57c9a). Latest CI and physical voice testing remain unverified.


## 2026-10-16 — Save checkpoints through Dialogue
Added explicit `контрольная точка: stage; task; status; next step; blockers (optional)` command with status validation and SQLite persistence (2311b93). Added restart-persistence and invalid-input tests (8c35ef7). CI for this commit awaits confirmation.


## 2026-10-16 — Explicit backup restore
Added `Projects.restore_backup(source, destination)`: validates SQLite integrity and the projects table, restores only to a new path, refuses overwrite, and cleans partial output on failure (cf002f6). Added restore/validation regression test (c9fd67c). CI awaits confirmation.


## 2026-10-16 — Dialogue project export and deletion
Added Russian commands for exact-name project export and deletion gated by a separate confirmation; mismatched confirmation cancels deletion (3d01a19). Tests cover JSON export, mismatch protection and conversation-history preservation (c81fd92). CI run #1393 is in progress.


## 2026-10-16 — Deletion confirmation safety
Review found pending deletion could survive an unrelated utterance. Fixed: cancel, stop and any unrelated input clear the pending deletion; added regression test (0bb6f90, c801dc4). CI for this fix is pending.


## CI result — Memory Core, 2026-10-16
GitHub Actions #1403 passed: Windows and Ubuntu success for c801dc4. Automated regression coverage for export/deletion and cancellation of pending deletion is green. Hardware acceptance and manual restore procedure remain outstanding.


## 2026-10-16 — Memory Core recovery runbook
Added bilingual backup and restore instructions: docs/ru/MEMORY_CORE_RECOVERY.md and docs/en/MEMORY_CORE_RECOVERY.md. The runbook covers integrity checks, overwrite protection and automated-test limits; physical rehearsal remains deferred until “Выгружаем”.


## Roadmap reconciliation — 2026-10-16
Memory Core software passed CI #1403 on Windows/Ubuntu; persistence, deferred ideas, migration, export and recovery are covered by tests, and bilingual recovery runbooks are in place. Full acceptance is not claimed without physical rehearsal/owner sign-off. NNC spec order: N0 voice-core hardware acceptance; N1/N2/N3 precede first MicroModel N4. Single next action: wait for “Выгружаем” and run N0.


## 2026-10-17 — HEAD and GitHub Actions reconciliation
**Branch checked:** `feature/dialogue-project-memory`. **Audited HEAD:** `1cf6a798075bfd668cfaebf771dcff061d66228b` (commit dated 2026-10-16 15:27:32 UTC). Comparing it with functional checkpoint `c801dc47bef1bdc2bb13e1ac3b5c9e69df321b25` shows 16 subsequent documentation-only commits; no functional code changed after that checkpoint.
**Verified checks:** GitHub Actions #1403 for `c801dc4` succeeded on `windows-latest` and `ubuntu-24.04`; #1428 (push) and #1429 (pull request) for HEAD `1cf6a79` succeeded on both platforms. The latest two runs validate the current documentation revision; the functional checkpoint is covered by #1403.
**Confirmed state:** Memory Core / Stage 03 software criteria are documented as complete to the extent covered by automated tests; RU/EN recovery runbooks are present. Neural Core was not reopened. `main` was not changed.
**Blockers:** Physical Voice Core N0 acceptance on Windows 10, resource measurements and acceptance record remain outstanding; a manual Memory Core backup-recovery rehearsal and owner sign-off are also outstanding. Passing CI does not replace these checks.
**Next task (do not change stage):** wait for the owner's “Выгружаем” command, then back up the test installation and follow `docs/ru/VOICE_N0_ACCEPTANCE.md`. Do not update the laptop before authorization.


## 2026-10-18 — daily audit: no changes detected
Compared `feature/dialogue-project-memory` with the previously verified HEAD `42add2765d6c286ba188dd83761fdb276b3b4c49`; comparison returned `identical`. No new commits or file changes were found. GitHub Actions #1433 for the current HEAD completed successfully. No new test results for the past day were detected. Blockers unchanged: physical Voice Core N0 acceptance on Windows 10 and the manual Memory Core backup-restore rehearsal remain outstanding. Next task, without changing stages: after the owner says “Выгружаем”, back up the test installation and follow `docs/ru/VOICE_N0_ACCEPTANCE.md`. CURRENT_STATUS was not changed.


## 2026-10-20 — daily audit: no new functional changes detected
Branch HEAD: `e49f1ba89f4085ed632d177ebce7404308c5b510`. Compare from `cdd98488be8f364ef9e1310ffd8edd3cdda6962e` shows one documentation-only commit touching `docs/ru/DAILY_LOG.md`; no functional code or tests changed. GitHub Actions #1438 (push, run `39205219506`) and #1439 (pull request, run `39205224409`) passed; unit-test jobs passed on Windows and Ubuntu. Blockers unchanged: physical Voice Core N0 acceptance/resource measurements and manual Memory Core backup-restore rehearsal. Next: after “Выгружаем”, back up the test installation and follow `docs/ru/VOICE_N0_ACCEPTANCE.md`. `main` and roadmap stage unchanged.


## 2026-10-21 — daily audit: no functional changes detected
Audited HEAD `7e807a1f00a06aed01703498bbaa7e69738c5e87`; one documentation-only commit since `e49f1ba89f4085ed632d177ebce7404308c5b510`. GitHub Actions #1440 (push, run 39376186105) and #1441 (pull request, run 39376190988) passed unit tests on Windows and Ubuntu. Blockers unchanged: Voice Core N0 hardware acceptance/resource measurements and Memory Core manual backup-restore rehearsal/owner sign-off remain outstanding. Next task: after “Выгружаем”, back up the test installation and run `docs/ru/VOICE_N0_ACCEPTANCE.md`. `main` and roadmap stage unchanged.

## 2026-10-24 — daily audit: no changes detected
Audited branch `feature/dialogue-project-memory`. HEAD at audit time: `118ea5d52e38ddb3d72766190648276411e0ea2c`; `main` HEAD: `7cfdadeefe7b6e82c820aa30e23645c0b656b116`. No new commits or GitHub Actions runs were found after 2026-10-22. The latest runs for HEAD `118ea5d` were #1448 (push) and #1449 (pull request); both completed successfully. Jobs `test (windows-latest)` and `test (ubuntu-24.04)` succeeded in both runs. No functional changes were detected. Blockers unchanged: physical Voice Core N0 acceptance and resource measurements on Windows 10 remain incomplete; the manual Memory Core backup-restore rehearsal and owner sign-off remain outstanding. `main` and the roadmap stage were not changed. Next task: after the owner says “Выгружаем”, back up the test installation and follow `docs/ru/VOICE_N0_ACCEPTANCE.md`. `CURRENT_STATUS.md` remains unchanged.

## 2026-10-25 — CI audit: new result confirmed
Branch checkpoint for `feature/dialogue-project-memory`: `8c8e2d007a79e5b1594206625e21b239bcc4194d`. The inspected commits `27646b794b61895d2814ef9e72f251ef582e6a19` and `8c8e2d007a79e5b1594206625e21b239bcc4194d` changed only `docs/ru/DAILY_LOG.md` and `docs/en/DAILY_LOG.md`, respectively; neither changed functional code or tests. GitHub Actions #1453 (run ID `40067653084`, pull-request run) completed successfully: `test (windows-latest)` and `test (ubuntu-24.04)` both succeeded. Blockers are unchanged: Voice Core N0 hardware acceptance and Windows 10 resource measurements remain incomplete; the manual Memory Core backup-restore rehearsal and owner sign-off remain outstanding. `main` and the roadmap stage were not changed. Next task: after the owner says “Выгружаем”, back up the test installation and follow `docs/ru/VOICE_N0_ACCEPTANCE.md`.

## 2026-10-26 — daily audit: CI result confirmed
Checked branch `feature/dialogue-project-memory`; audited HEAD before this documentation entry: `3ab6d0aa8e229f262b4d9d28501b86f9b64533f5`. Comparing that SHA with the branch returned `identical`: no commits after the checkpoint and no functional changes were found for the reviewed period. GitHub Actions #1459 (run ID `40166245759`) completed successfully; `test (windows-latest)` and `test (ubuntu-24.04)`, including the `Run unit tests` step, succeeded. This result applies to SHA `3ab6d0a`; it is not physical laptop acceptance. Blockers are unchanged: Voice Core N0 hardware acceptance and Windows 10 resource measurements are outstanding; the manual Memory Core backup-restore rehearsal and owner sign-off are outstanding. `main` and the roadmap stage were not changed. Next task: after the owner says “Выгружаем”, back up the test installation and follow `docs/ru/VOICE_N0_ACCEPTANCE.md`.

## 2026-10-27 — daily audit: CI completed successfully
Checked branch `feature/dialogue-project-memory`; audited HEAD is `c1f27b0b0abe73c0f6f82a2efd750318caac9cf6`. No commits were found after this SHA. GitHub Actions #1464 (push, run ID `40273844348`) and #1465 (pull request, run ID `40273845817`) for SHA `c1f27b0` completed successfully. The `Run unit tests` step succeeded on both Windows (`windows-latest`) and Ubuntu (`ubuntu-24.04`). This confirms automated CI tests for the referenced SHA, not physical laptop acceptance. `main` remains at `7cfdadeefe7b6e82c820aa30e23645c0b656b116`; `main` and the roadmap stage were not changed. Blockers are unchanged: Voice Core N0 hardware acceptance and Windows 10 resource measurements remain incomplete; the manual Memory Core backup-restore rehearsal and owner sign-off remain outstanding. Next task: after the owner says “Выгружаем”, back up the test installation and follow `docs/ru/VOICE_N0_ACCEPTANCE.md`.

## 2026-10-28 — daily audit: no changes detected (изменений не обнаружено)
Checked branch `feature/dialogue-project-memory`; HEAD remains `ca1bf8f463ff33eb1d48d1c4a491c0d2a910033a`, with no commits after this checkpoint. GitHub Actions #1466 (push, run ID `40458284739`) and #1467 (pull request, run ID `40458287578`) for SHA `ca1bf8f` completed successfully: `Run unit tests` succeeded on `windows-latest` and `ubuntu-24.04`. `main` remains at `7cfdadeefe7b6e82c820aa30e23645c0b656b116`; status files and roadmap stage were not changed. Existing blockers remain: Voice Core N0 hardware acceptance and Windows 10 resource measurements are incomplete; the manual Memory Core backup-restore rehearsal and owner sign-off remain outstanding. Next task: after the owner says “Выгружаем”, back up the test installation and follow `docs/ru/VOICE_N0_ACCEPTANCE.md`.

## 2026-10-29 — daily audit: CI results confirmed
Audited branch `feature/dialogue-project-memory`. Checkpoint HEAD before this entry: `115ce75ca25c697274593823cf71cd74409071a3`; no functional code changes were found. Commits `4ecfc6ed7482fcc94cf7953b4d93b725202c1af1` and `115ce75ca25c697274593823cf71cd74409071a3` updated only the Russian and English daily logs, respectively.
**GitHub Actions:** #1468 (run ID `40639378452`), #1469 (`40639381856`), and #1470 (`40639384816`, pull request) completed successfully. The `Run unit tests` step succeeded on Windows (`windows-latest`) and Ubuntu (`ubuntu-24.04`). This confirms CI for documentation-only revisions; those commits did not change functional code or tests.
**Blockers unchanged:** Voice Core N0 hardware acceptance and Windows 10 resource measurements remain incomplete; the manual Memory Core backup-restore rehearsal and owner sign-off remain outstanding.
`main` remains at `7cfdadeefe7b6e82c820aa30e23645c0b656b116`; the roadmap stage is unchanged.
**Next task:** after the owner says “Выгружаем”, back up the test installation and follow `docs/ru/VOICE_N0_ACCEPTANCE.md`.


## 2026-10-30 — daily audit: no changes detected (изменений не обнаружено)
Checked branch `feature/dialogue-project-memory`; audited HEAD: `bffa6a640bb7b538345ab9264736bccf09cc35e6`. No commits were found after the previous audit checkpoint. The October 29 comparison contained changes only in four documentation files (`docs/ru/DAILY_LOG.md`, `docs/en/DAILY_LOG.md`, `docs/ru/CURRENT_STATUS.md`, and `docs/en/CURRENT_STATUS.md`); functional code and tests were unchanged. GitHub Actions #1475 (push, run ID `40823266312`) and #1476 (pull request, run ID `40823272859`) for HEAD `bffa6a6` completed successfully: `Run unit tests` succeeded on `windows-latest` and `ubuntu-24.04`. `main` remains at `7cfdadeefe7b6e82c820aa30e23645c0b656b116`; `main` and the roadmap stage were not changed. Blockers remain unchanged: Voice Core N0 hardware acceptance and Windows 10 resource measurements are outstanding; the manual Memory Core backup-restore rehearsal and owner sign-off remain outstanding. Next task: after the owner says “Выгружаем”, back up the test installation and follow `docs/ru/VOICE_N0_ACCEPTANCE.md`. Neither `CURRENT_STATUS.md` file was changed during this audit.

## 2026-12-20, 08:54 MSK — memory integration and full regression
Checked the three PDFs and HEAD `99d59e15bba57202e18c47e899a9ad7d8c0dc59a`, CI #1478 (194 tests). Detected undiscovered `tests/`, invalid regexes, latest-updated project selection, memory routing bypasses and stale confirmations. Fixed routing, selection persistence, confirmation handling and SQLite recovery; added five end-to-end software tests. Full discovery exposed and resolved prior faults: missing Brain/OwnerPolicy/PROTECTED imports, false research status reporting, tool capability wording, PCM/voice fixtures, CI encoding and an SQLite handle blocking temporary-directory cleanup. Permission checks were not weakened; results are confirmed by regression logs.
Commits: `b61ce67d4b5d94d9fe14ed6a020b9ebecf32d551`, `647151b1d2e0fb401d0b8eb6ad80fbbfe6183705`.
Files: `jarvis/assistant.py`, `jarvis/dialogue.py`, `jarvis/projects.py`, `jarvis/modes.py`, `jarvis/voice_session.py`, `jarvis/local_llm.py`, `jarvis/ollama_stream.py`, `jarvis/autonomous_learning.py`, `jarvis/self_improvement.py`, `tests/__init__.py`, `tests/test_assistant_project_continuity.py`, `tests/test_piper_speech.py`, `tests/test_self_improvement.py`, `tests/test_voice_id_worker.py`, `tests/test_voice_session_flow.py`, `tests/test_voice_wake_integration.py`, `tests/test_project_migration.py`, `.github/workflows/tests.yml`. CURRENT_STATUS, DAILY_LOG and WORK_PROTOCOL RU/EN also updated.
Tests: local 535/535 (Python 3.12); CI #1480 Ubuntu success, Windows failure — 18 errors; GitHub Actions #1482 (run 50588145956): Windows and Ubuntu succeeded, 535 tests each; job logs verified.
Blockers: N0 hardware acceptance, manual Memory Core restoration, inaccessible unpaid VPS; no native weights. `main`, laptop and server untouched; no spending.
Stopping point: software fixes in the branch; hardware acceptance not claimed.
Next action: prepare offline non-destructive N1 verification on fixtures without connecting to VPS or changing the formal stage.

## N1 — offline preparation — 2026-12-25, 07:20 MSK

- Reconciled all three PDFs dated 2026-10-16, HEAD becef57216acf54e1ca4ef330760518bf88af731, CI #1484 success (535 tests).
- Formal N0 remains unaccepted. Owner-authorized offline N1 preparation completed without a VPS (Master 3 / Engineering 05).
- Commit `96cb74e9181c64191174b7d53825bc6e7168f3cc`: `jarvis/infrastructure_audit.py`, change to `jarvis/system_metrics.py`, `tests/test_infrastructure_audit.py`, `.gitignore`, `docs/{ru,en}/N1_OFFLINE_AUDIT.md`. Local inventory config validation, CPU/RAM/disk without network, unit/requirements/artifact hashes, SQLite checks and queue/source aggregates, snapshot/restore with SHA-256 and no overwrite.
- Local tests 555/555, 20 new tests; CI #1486 (run 51723427545): Windows and Ubuntu success, each job log shows 555 tests. No final regression failures.
- N1 not accepted: actual services, configuration, paths, permissions, installed dependencies, live backups and synchronization unverified. No server connection. No native weight training. Laptop and main unchanged; no spending.
- Single next action: prepare an offline rehearsal of targeted versioned-code delivery, healthcheck and rollback using a synthetic copy (Master 3), without switching live services or claiming acceptance.


## Current checkpoint — 2026-12-25, 07:29 MSK

- Reconciled all three PDFs dated 2026-10-16, initial HEAD `4fa30ccba339d1f38801a608de9f8c57c050bb7b`, CI #1488 success (555 tests).
- N1 / Master 3: offline delivery and rollback software rehearsal completed; live synchronization not accepted.
- Commits `ea15d4f94d1cf10ab2ac43be1744376fd2b2843e` and `99d6449b1c4625637f32dbf6fa3ea8c97d752ce9`: `jarvis/release_delivery.py`, `tests/test_release_delivery.py`, `.github/workflows/tests.yml`, `docs/{ru,en}/DELIVERY_REHEARSAL.md`. Exact Git SHA export, separate profiles, SHA-256, file/syntax checks, staging, atomic JSON pointer, locking, verified rollback, user data exclusion.
- Local 565 tests; CI #1490 exposed an unclosed SQLite connection in the Windows test fixture. Fixed with explicit close; CI #1492 succeeded on Windows and Ubuntu, 565 tests each, both profiles (125/19 files) checked from actual revision with matching manifest hashes.
- Limits: no network transfer, dependency installation, actual service startup/healthcheck, process switching or physical restore verification. Server profile provisional. Installer, laptop, VPS and main unchanged. N0/N1 not accepted; native weights not trained.
- Single next action with owner approval: offline audit of existing knowledge stores and data provenance (Master 4 / N2), without formal N0/N1 closure or weight training.

---


## Current checkpoint — 2026-12-25, 08:09 MSK

- Reconciled all three PDFs dated 2026-10-16, initial HEAD `ff65ee58b18853388f7c6bb3e6acc8ccd5af102d`, CI #1494 success (565 tests). Owner approved continued offline work.
- Master 4 / N2–N3: scoped retrieval and strict corpus preparation implemented without a new database. `jarvis/{facts,brain,knowledge_search,assistant,dialogue_corpus,dialogue_export,dataset_factory,release_delivery}.py`, `voice_chat.py`, `ai_chat.py`, `tests/test_{knowledge_access,dataset_factory}.py`, `.gitignore`, `docs/{ru,en}/KNOWLEDGE_DATASET_CONTOUR.md`.
- Commit `c50955c784b107cf3096a359526b189d95dccbb9`: additive migrations preserving old rows, fact provenance, isolated project UUID/name retrieval, separate learning database, no automatic history/private-record ingestion for training. Explicit consent, review, rights and privacy attestation; reproducible manifest, SHA-256, deduplication, grouped train/validation/test, conflict/public-benchmark checks, revocation/deletion.
- Local 579 tests (14 new); CI #1496 success on Windows and Ubuntu, 579 tests each; delivery rehearsal 126/24 files, matching hashes on both systems. No final regression failures. Verified main: `7cfdadeefe7b6e82c820aa30e23645c0b656b116`.
- Master 4/N2/N3 acceptance incomplete: synthetic data only; no actual permitted corpus, hidden holdout, model baseline, manual rights/privacy verification or hardware record. Heuristics cannot guarantee absence of all PII/semantic duplicates. N0/N1 also unaccepted. Laptop and VPS unchanged, no spending or weight training.
- Single next action: build and manually accept a first permitted microcorpus and independent holdout without private conversations.

---


## Current checkpoint — 2026-12-25, 09:38 MSK

- Reconciled three PDFs dated 2026-10-16, HEAD `3f2b1e7b10e7087064398c221d47670a64298f1e` and CI #1498 success (579 tests). Owner requested starting programming education without a paid server.
- Master 4 / N3: original Python Foundations v1 course (20 lessons, 63 reference checks), integrated with existing DialogueCorpus and PythonPracticeRunner. Commit `3780911c44a31c7ba1617dc45b4d36000be91d4d`: `jarvis/programming_curriculum.py`, `jarvis/release_delivery.py`, `tests/test_programming_curriculum.py`, `docs/{ru,en}/PYTHON_ACADEMY_V1.md`.
- Course SHA `53de8b85debd5be97d0c423f138cb20864eaaa6a6ad41569e3c0d35f8d394eac`. Temporary staging: 20 pending, 0 authorized; repeat import safe. Separate private set of 10 holdout tasks saved outside GitHub, SHA `d48f82c58b9669270bf687eb2a9cc765b8e2f9a3767ef2eee9d29bae6a212a08`. Reference solutions tested, not the model.
- CI #1500 success Windows/Ubuntu, 583 tests each, profiles 127/26 files. Local 583 tests, no regression errors. main verified unchanged. Live database, laptop and VPS untouched, no spending.
- No real Qwen/JARVIS run, weight changes or N3 closure; rights/privacy/content review, holdout and baseline required. Live N0/N1/N2 remain unaccepted.
- Single next action: one-time acceptance of this exact course for strict export (rights, privacy, content).

---


## Current checkpoint — 2026-12-25, 10:36 MSK

- Reconciled three PDFs dated 2026-10-16, HEAD `7a8e5758074e37a9e7ef3c3036da0941b326bf4c` and CI #1502 success (583 tests). Owner's “Next stage” after the one-time course approval request interpreted as consent for this original course only.
- Master 4 / N3: first authorized Python microcorpus actually built. Commit `68d8aac99e31ec006cae93a104ece7f8d6d83423`: `jarvis/programming_curriculum.py`, `tests/test_programming_curriculum.py`, `docs/{ru,en}/PYTHON_MICROCORPUS_V1.md`. Build uses temporary DialogueCorpus, explicit attestations, Dataset Factory, holdout check and repeat export of same snapshot. No live DB changes.
- 20 examples, train 16 / validation 2 / test 2, zero duplicates; 63 reference checks, 10 independent holdout references rechecked, holdout excluded from archive. Dataset SHA `9f298f0374cbbb6ece0ccdf39321fd8ac6c3aeb7ea3caf9267b0cdb3115f1948`. ZIP in private project Library, SHA `8dcf16435bbe98c66625e5f89b097e3de0d808dc930933c7af09b894c2db94b8`. Same-snapshot exports matched byte for byte.
- CI #1504 success Windows/Ubuntu, 585 tests each, profiles 127/26 files; local 585 tests, no regression errors. main verified unchanged. Laptop/VPS untouched, no spending.
- No real model baseline or weight training. Microcorpus too small to infer model competence; exact overlap checks do not guarantee semantic isolation. N3/Master 4 and previous N0/N1/N2 acceptance remain open.
- Single next action: measure baseline of an actual available model using the independent holdout, without training or revealing its reference answers. Record blocker if device unavailable.

---


---

# Checkpoint — 2026-12-25, 11:29 MSK

- Reconciled the three PDFs dated 2026-10-16 and HEAD `9bea06e7df320b5fbbee57f4305e8dae13af460a`; CI #1508 success, Windows/Ubuntu 585 tests each. All 277 existing Python files in local snapshot matched source HEAD git blob SHAs. The architecture proposal is not acceptance.
- Owner-requested offline Mathematics Core v0.1 preparation for civilian educational tasks: `jarvis/mathematics_core.py`, `tests/test_mathematics_core.py`, commit `d96f7f80d483ea630495a21f3ba8e4fa3567b74e`. Exact rational arithmetic, linear equation and linear system with residual verification, rectangle area/perimeter, polynomials, polynomial derivative and definite integral, descriptive statistics and rational root bracket. Strict bounded data-only contract, no eval, network, model or hardware control. Results include method, version and exactness.
- Local 594/594, 9 new tests; CI #1510 triggered, outcome unverified at recording time. No Assistant/voice integration, math training or weight changes. This is a calculator, not a universal mathematical neural model; independent assessment and acceptance remain needed.
- N4: recovered private v0.0.4 archive, SHA-256 `38adbb4a7590f2fc54d971062e552689ac8c4b5c61fe11780ba50216157099c8`, all 7 file CRCs valid. Historical report.json: candidate rejected, validation exact 0/40 and heldout exact 0/60; lower loss is not improved exact answers. README reports retaining v0.0.2; tensor equality and an independent rerun of baseline were not verified (PyTorch unavailable in current environment). Weights were not published or executed.
- N0–N4 and hardware criteria remain unaccepted. main, laptop and VPS untouched; no spending.
- Single next action: safely load saved checkpoint in an available compatible CPU environment and repeat independent baseline without changing weights.



## 2026-12-25, 13:53 MSK — N3, dataset preparation v0.3.2

Reconciled the three October 16 PDFs, v0.3.1 archive and branch at a698353289daf3cdac1138d5491710f7586641f8 (CI #1522, 601 tests per OS). Logs lagged math commits and separate experiments. The 1B source archive includes structural checks only. No 1B weights.

Commit f836ed6a2fb3554f4f1e9e7d9b67f4773a4fe83d adds jarvis/{native_tokenizer,native_dataset,science_curriculum}.py and tests/test_native_dataset.py. Ported v0.3.1 native BPE with merge validation. Input is a verified Dataset Factory export with a trusted SHA. Two Python course builds matched byte for byte. Of 20 examples only 16 were used to fit BPE, 2 reserved for validation and 2 for testing. All 20 round-tripped, maximum 153 tokens. Pilot vocabulary 1024, SHA-256 d77d8bbdeb5f0282a82f2d963005e7c067d042e56de4170f93815c07e441ca4c.

Separate RU/EN preview contains 400 records with one template per topic across 10 topics. Whole families split 320/40/40. Excluded from training. No normalized exact matches with 10 private Python prompts. Semantic independence unproven. Both datasets kept outside Git. Local 607 tests. CI #1524 passed with 607 tests each on Windows and Ubuntu.

No weight training, N0 and N3 remain open. Laptop and VPS untouched. Roll back by reverting the code commit, keeping the original export. Next action — review content and rights of bilingual exercises before admission.
