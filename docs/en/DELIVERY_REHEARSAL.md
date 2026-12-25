# N1 — offline delivery and rollback rehearsal

Software preparation for Master Roadmap stage 3, engineering specification section 05 and native specification N1. Not laptop or server acceptance.

- `jarvis/release_delivery.py` exports ordinary Git blobs from an exact commit SHA, not the dirty worktree. The laptop profile includes existing Python modules, entrypoints, required web files and dependency lists. The provisional server profile includes a restricted set of learning and audit modules; the actual server inventory requires on-device verification.
- The manifest binds target, commit SHA, file sizes and SHA-256 digests. Its digest is separately checked. Extra files, links, wrong targets and invalid Python syntax are rejected.
- Rehearsal creates a new isolated directory only. Staging precedes activation; a JSON version pointer is replaced atomically, with expected-state checks, locking and rollback to a verified previous version.
- Databases, journals, weights, configurations, secrets and user data are excluded. The existing N1 SQLite snapshot mechanism is unchanged. A test checks preservation of a separate database during version changes.
- Windows/Ubuntu CI runs the full test suite and builds both profiles from the actual checked-out Git commit in a temporary directory.

Limits: no network delivery, dependency installation, service execution, real process switching, release signatures or power-loss durability guarantee. Commit and manifest digests must come from a trusted source; syntax checks are not service health checks. The rehearsal directory must be under exclusive operator control. An interrupted operation leaving a lock requires diagnosis, not automatic lock removal.

The Windows installer is unchanged. Do not update the laptop until the owner says “Выгружаем”; do not pay for or deploy a VPS. Future acceptance requires actual device audit, verified data snapshot, test-area installation, real service startup/healthcheck, rollback verification and N0/N1 records. Until then stage 3 remains open for hardware acceptance.
