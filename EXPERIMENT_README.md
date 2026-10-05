# Multi-snapshot generalization experiment

This experiment repeats the existing Miner / AI / Optimized candidate-block pipeline on **temporally separated local mempool windows**, using **the same frozen models**. It does not retrain, does not change packing methodology, and does not evaluate the full Bitcoin mempool.

## How to collect snapshots

```bash
python multisnapshot_evaluation.py --mode collect --n-snapshots 8 --delay-seconds 75 --min-pool-size 400
```

This uses the existing mempool.space client (`live_mempool.py` / `live_pipeline.poll_live_mempool_only`), keeps one `RollingMempoolState`, and writes a freeze after each wait.

## How to evaluate existing snapshots

```bash
python multisnapshot_evaluation.py --mode evaluate --block-limit 1000000
```

## How to collect and evaluate in one run (command used for the reported results)

```bash
python multisnapshot_evaluation.py --mode run --n-snapshots 8 --delay-seconds 75 --block-limit 1000000 --min-pool-size 400
```

Replay evaluation only (no new API calls):

```bash
python multisnapshot_evaluation.py --mode evaluate --block-limit 1000000
```

## Where outputs are saved

| Path | Contents |
|---|---|
| `snapshots/snapshot_YYYYMMDD_HHMMSS.parquet` | Frozen local window (txid, fee, fee_rate, size, weight, found_at, …) |
| `snapshots/snapshot_YYYYMMDD_HHMMSS.json` | Per-snapshot metadata |
| `snapshots/snapshots_index.json` | Index of all captured snapshots |
| `experiment_outputs/multisnapshot_results.csv` | One row per snapshot × policy |
| `experiment_outputs/multisnapshot_summary.csv` | mean / std / min / max across snapshots |
| `experiment_outputs/generalization_analysis.json` | Relative differences and win counts |
| `experiment_outputs/GENERALIZATION_FINDINGS.md` | Human-readable numbers from the CSV |
| `experiment_outputs/predicted_wait_across_snapshots.png` | Predicted-wait figure |
| `experiment_outputs/incentive_across_snapshots.png` | Incentive-score figure |
| `experiment_outputs/experiment_meta.json` | Block limit, weights, model hashes |

## Model files used (unchanged)

Loaded once with `joblib` / `models.load_model`. SHA-256 verified before, during, and after evaluation. `fit()` is never called.

| File | SHA-256 |
|---|---|
| `saved_models/regressor.pkl` | `30d55cb763d4d5526a7b967634c3b09fb13097c58436e6389114b9c293f36c00` |
| `saved_models/ranker.pkl` | `6a7a22528b65116a419f9085fe4c0f747813f52d648893a93c998139ad4fd41e` |
| `saved_models/hybrid_calibrator.pkl` | `8d1c83ad9491bfff2f7119c3ded892344982023854d60196621b821d8721c406` |

## Fixed experimental conditions

- Feature generation: `feature_engineering.generate_live_features` with `reference_time = snapshot capture UTC` (replay-stable age).
- Inference: `models.apply_live_inference` (predict only).
- Miner: `block_builder.build_miner_block` (fee_rate descending, greedy fill).
- AI: `block_builder.build_ai_block` (hybrid `final_score`, greedy fill).
- Optimized: `optimizer.optimize_miner_with_ranker` with **fixed** `removal_rate = 0.10`.
- **Block limit: 1,000,000 bytes for every snapshot.** Competitive shrink (`compute_effective_block_limit` / `_effective_competitive_limit`) is **not** applied, so fill % is comparable.
- Hybrid weights: values from `config.py` (`HYBRID_FEE_WEIGHT=0.42`, etc.).

## Metric definitions

| Metric | Formula | Label |
|---|---|---|
| Transaction count | `len(block)` | Transaction count |
| Fill % | `sum(size) / 1_000_000 * 100` | Fill % vs fixed 1 MB byte limit |
| Incentive score | `sum(fee_rate)` | Incentive score (sum fee rate). **Not BTC, not satoshis, not miner revenue.** |
| Predicted wait | `mean(predicted_waittime)` | Model-predicted waiting time (s). **Not on-chain confirmation time.** |

`efficiency_score_pct` / `utility_score_pct` are **not** averaged across snapshots. They are min-max normalized within a three-policy comparison and are not absolute.

## Reported run (8 snapshots, 22 Aug 2026)

Snapshots were collected from mempool.space into one growing local rolling window (75 s apart). Network mempool count was ~74k–84k; local windows were 538–1,268 transactions (325–464 kB), so **the 1 MB block was never full**.

Mean ± std across the 8 snapshots:

| Policy | Predicted wait (s) | Incentive (sum fee rate) | Tx count | Fill % |
|---|---|---|---|---|
| Miner | 223.58 ± 124.83 | 1031.69 ± 511.76 | 900.5 ± 256.1 | 39.67 ± 4.99 |
| AI | 223.37 ± 124.61 | 1031.46 ± 511.76 | 896.5 ± 256.1 | 39.52 ± 4.99 |
| Optimized | 223.58 ± 124.83 | 1031.69 ± 511.76 | 900.5 ± 256.1 | 39.67 ± 4.99 |

- AI predicted wait < Miner: **6 / 8** snapshots (mean reduction **0.09%**).
- Optimized predicted wait < Miner: **0 / 8** (Optimized matched Miner; the whole local window fit in 1 MB, so remove-and-refill restored the same set).
- AI incentive vs Miner: **−0.02%** (AI dropped 4 txs via the existing fee-floor filter).

## Limitations

- Local windows are **not** the complete Bitcoin mempool.
- Snapshots are a **growing recent subset** of one rolling state, not independent full-mempool draws.
- Under a fixed 1 MB cap, local bytes stayed < 47% fill, so policies had little packing contention.
- Predicted wait rises across S1→S8 largely because transactions remaining in the rolling window **age**; this is a model-input effect, not measured confirmation time.
- Results support statements only about **these tested local windows**, not Bitcoin-wide generalization.
