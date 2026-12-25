# N1: offline server-learning audit preparation

Specification 2, N1; related to Master 3 and Engineering 05. N0 is not accepted.
This is a tool for a **local inventory copy**, not a VPS installer or availability
check. It starts no services, uses no Ollama or network, creates no live
tables, and trains no weights.

## Contract
Explicit schema-1 JSON config, example for a synthetic test copy:
```json
{
  "schema": 1,
  "database": "learning.db",
  "units": {
    "jarvis-collector": "units/jarvis-collector.service",
    "jarvis-learning": "units/jarvis-learning.service"
  },
  "requirements": "requirements.txt",
  "artifacts": {},
  "minimum": {"cpu_count": 1, "ram_available_mib": 128, "disk_free_mib": 256}
}
```
Paths are relative to the explicit root; links and escapes are rejected.
Thresholds are examples for light inventory, not training requirements.
`artifacts` maps relative paths to expected SHA-256; an empty map verifies no
weights or datasets.

Python CLI interface (`python -m jarvis.infrastructure_audit --help`):
- audit: --root, --config; exit 0 local inventory passed, 1 blockers found,
  2 incorrect configuration/operation.
- snapshot: source, destination; SQLite backup API, quick_check, SHA-256.
- restore: source, destination, --sha256; checksum and quick_check, publish
  to a new file only, never replace an existing destination.

Reports show current host OS, Python/SQLite, CPU, available memory and disk,
SHA-256 of specified unit files/requirements/artifacts, and aggregate
learning_events, learning_goals, academy_sources, learning_research_attempts
counts. No unit contents, URLs, records or secrets. Unknown metrics or missing
tables are not success. Host metrics do not guarantee container quotas.
Unit files and requirements are inventoried only: actual service execution,
configuration semantics, installed dependencies, networking and permissions
require live checks.

Keep snapshots and config outside GitHub in a private directory. SQLite
opens read-only (WAL/SHM sidecars may be used); only inspect authorized data.
Backup includes all tables and committed WAL data. Publication uses a
temporary file and hard link without overwriting; filesystems without
hard-link support fail closed. Restoration rehearses recovery, not switching
the live database. No automatic SSH, deployment, installation or spending.

Final N1 acceptance: obtain authorized access, inspect actual unit files,
service state and schedules, permissions, DB, components and dependencies;
compare checksums and rehearse recovery on a private copy. Only then accept
N1. N0 is a separate blocker.
