# Multi-snapshot generalization findings

These numbers are computed from `multisnapshot_results.csv`.
Waiting time is **model-predicted**, not on-chain confirmation time.
Incentive is **sum(fee_rate)**, not BTC and not miner revenue.
Snapshots are **local recent transaction windows**, not the full Bitcoin mempool.

- Snapshots evaluated: **8**
- Fixed block limit: **1,000,000 bytes**
- Optimizer removal_rate: **0.1** (fixed)
- Competitive shrink: **not applied**

## Snapshot timestamps (UTC)

- `S01_20260822_045629`: 2026-08-22T04:56:29.816713+00:00
- `S02_20260822_045754`: 2026-08-22T04:57:54.856733+00:00
- `S03_20260822_045911`: 2026-08-22T04:59:11.689117+00:00
- `S04_20260822_050029`: 2026-08-22T05:00:29.030125+00:00
- `S05_20260822_050146`: 2026-08-22T05:01:46.249797+00:00
- `S06_20260822_050305`: 2026-08-22T05:03:05.145073+00:00
- `S07_20260822_050426`: 2026-08-22T05:04:26.101102+00:00
- `S08_20260822_050546`: 2026-08-22T05:05:46.648465+00:00

## Mean ± std (across snapshots)

### Model-predicted waiting time (s)

- Miner: 11021.0201 ± 2081.5348 (min 7895.3571, max 13435.9718, n=8)
- AI: 10794.8596 ± 2352.6383 (min 6653.4465, max 13337.8179, n=8)
- Optimized: 11021.0201 ± 2081.5348 (min 7895.3571, max 13435.9718, n=8)

### Incentive score (sum fee rate)

- Miner: 1181.6682 ± 681.8717 (min 490.0893, max 2383.6771, n=8)
- AI: 1180.9953 ± 680.9594 (min 489.8694, max 2379.8323, n=8)
- Optimized: 1181.6682 ± 681.8717 (min 490.0893, max 2383.6771, n=8)

### Transaction count

- Miner: 888.1250 ± 273.3341 (min 522.0000, max 1291.0000, n=8)
- AI: 876.8750 ± 261.6407 (min 518.0000, max 1229.0000, n=8)
- Optimized: 888.1250 ± 273.3341 (min 522.0000, max 1291.0000, n=8)

### Fill % (vs fixed byte limit)

- Miner: 37.7589 ± 4.7121 (min 31.7531, max 45.1897, n=8)
- AI: 37.4633 ± 4.4524 (min 31.6082, max 43.8384, n=8)
- Optimized: 37.7589 ± 4.7121 (min 31.7531, max 45.1897, n=8)

## Relative differences (from snapshot-mean values)

- AI vs Miner predicted-wait reduction: 2.05%
- Optimized vs Miner predicted-wait reduction: 0.00%
- AI vs Miner incentive change: -0.06%
- Optimized vs Miner incentive change: 0.00%

## Per-snapshot predicted-wait comparisons

- AI predicted wait < Miner predicted wait: **8 / 8**
- Optimized predicted wait < Miner predicted wait: **0 / 8**

`efficiency_score_pct` was **not** averaged across snapshots because it is min-max normalized within each snapshot.

