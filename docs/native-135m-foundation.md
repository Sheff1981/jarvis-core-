# Continued foundation pretraining (135M)

This experimental language-training line migrates the latest accepted dialogue
checkpoint, including optimizer moments and the 32k vocabulary. It then uses
its own saved checkpoint and byte/token cursor for continuation.
It does not replace the accepted dialogue line.

Data source: Wikimedia Wikipedia 20231101.ru, revision
90f4255398cf28a623e5843079bd99bce484e8ba, first of 21 Parquet shards.
The source is approximately 581 MB compressed. The preparation job downloads
the whole first shard, filters oversized/tiny/non-Russian records, normalizes NFC,
deduplicates complete texts and splits documents by content hash before packing.
Article IDs, URLs, titles, hashes, source revision and split hashes are recorded.
No source text is committed or publicly released by this workflow.

The Rust trainer predicts all next tokens in each article, using BOS once and
EOS only at the end of the article. Windows of 128 inputs advance without
skipping or duplicating targets. 108 fresh text windows and 12 dialogue
replay windows per 120 updates are intended to reduce dialogue regression.
Held-out text loss/perplexity and dialogue loss/accuracy/exact generations
are reported separately. An experimental checkpoint is saved even if the
dialogue score worsens so we can investigate foundation progress without
overwriting the existing accepted dialogue models. It is not promoted into
the production dialogue chain by the foundation workflow.

A fresh run resolves the most recent saved foundation artifact, verifies its
checksums and requires identical source frames and index. It refuses to reset
upon expiration of the latest artifact. Permanent archive restoration must
be configured before expiry. The workflow runs eight sequential 120-update jobs (960 updates total), each
with a 330-minute limit and an archived checkpoint. Each subsequent job consumes
the preceding job's exact saved artifact. On interruption a new campaign resumes
from the greatest saved marker, keeping completed rounds. First-shard data is
reconstructed and compared byte-for-byte before continuation. GitHub-hosted
compute and repository storage limits apply. This is a bounded development and
training-validation campaign, not an unlimited self-relaunching service.
