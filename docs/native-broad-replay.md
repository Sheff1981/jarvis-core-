# Native 135M broad replay

The four sequential jobs request 40 updates each. A failed retention check
retries 20 updates at lower learning rates from the original verified parent.
All retries retain the 14 fresh train windows, 5 historical train windows,
1 TSV lesson mix per 20 optimizer updates. These are not token shares.

The history reader starts at byte 9 on migration. It reads sequentially up to
the parent cursor, wrapping only at that boundary. The fresh reader alone
advances cursor.txt. retention.json carries history_cursor and continual.replay_cursor.
Both files are protected by the checkpoint checksum manifest. completed_frames
counts train records finished in this round, including a partial record resumed
from the parent. Do not count frames_touched as unique dialogues or count
rejected attempts as accepted training.

Restart the day workflow after interruption to resolve the highest marked
checkpoint. Uncommitted updates are repeated. The workflow stops after four
jobs or exhausted retries. It depends on the normalized artifact from run
52174443424. Restore it from the private jarvis-data draft before expiry or
configure a replacement source. Never initialize fresh weights on a missing parent.

    python -m unittest discover -s tools -p test_train_135m_recovery.py
    cargo test --manifest-path native-reference/Cargo.toml --bin jarvis-dialogue-mass
