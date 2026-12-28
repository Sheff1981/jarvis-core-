# Native dialogue quality gates

Status: proposed engineering acceptance contract, not measured results.

## P0 order
1. Verify existing run 52213858834 without cancellation. Verify each artifact, parent, cursor, retention, archive and restore.
2. Census normalized corpus with checkpoint tokenizer: target tokens, role counts, EOS, length quantiles, exact and near duplicate clusters, contamination across splits.
3. Freeze independent Russian exam v1 (at least 500 prompts), never use in training or replay. Record prompt, output, stop reason, expected class, checkpoint digest; evaluate semantic relevance, identity, follow-up, instruction following, repetition and retention.
4. Record checkpoint provenance: code revision, model/optimizer/tokenizer hashes, dataset and curriculum hashes, step, cursor, cumulative target/replay/mass tokens and unique dialogues. Unknown historical counters must remain unknown.
5. Separate candidate from accepted and dialogue-capable status. Reject semantic retention regression even if token loss improves. Proposed short-dialogue gates: EOS >=95%, empty <2%, pathological repetition <5%; calibrate semantic thresholds on independent exam before promotion.

## P1
Complete profiling CI; benchmark frozen full 135M updates. Keep scalar reference, test safe disjoint threading at 1/2/4 workers, preserve transactional AdamW and bitwise equality. Do not promote slower kernels. Change replay only from measured retention curves.

## P2
Native assistant interface, ARM64 inference, voice integration and typed permission-checked intents after language gates. No paid servers, no core main changes, no interruption of active training. Preserve prior checkpoints and verify archive restore. Existing runtime remains intact.
