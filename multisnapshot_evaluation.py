"""
Multi-snapshot generalization evaluation.

Uses the existing frozen XGBoost artifacts and existing Miner / AI / Optimized
builders. Does not call fit() or write model files.

Capture temporally separated local mempool windows from mempool.space, then
evaluate each window under a FIXED byte limit (no competitive shrink).

Example:
    python multisnapshot_evaluation.py --mode run --n-snapshots 8 --delay-seconds 75
    python multisnapshot_evaluation.py --mode evaluate
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from block_builder import (
    build_ai_block,
    build_miner_block,
    calculate_block_size,
)
from config import (
    BLOCK_SIZE_LIMIT,
    HYBRID_DENSITY_WEIGHT,
    HYBRID_EFFICIENCY_WEIGHT,
    HYBRID_FEE_WEIGHT,
    HYBRID_LATENCY_BONUS_WEIGHT,
    HYBRID_LATENCY_WEIGHT,
    HYBRID_RANK_WEIGHT,
    HYBRID_UTILIZATION_WEIGHT,
    LIVE_BACKGROUND_POLL_SECONDS,
    LIVE_BOOTSTRAP_POLL_LIMIT,
    LIVE_TICK_POLL_LIMIT,
    MIN_REALISTIC_POOL_SIZE,
    MODEL_FEATURES,
    MODELS_DIR,
    PROJECT_ROOT,
)
from feature_engineering import generate_live_features
from live_mempool import (
    RollingMempoolState,
    bootstrap_live_pool,
    fetch_mempool_stats,
)
from live_pipeline import poll_live_mempool_only
from models import apply_live_inference, load_model
from optimizer import optimize_miner_with_ranker
from scoring import HybridScoreCalibrator


SNAPSHOT_COLUMNS = (
    "txid",
    "fee",
    "fee_rate",
    "size",
    "vsize",
    "weight",
    "value",
    "found_at",
)

POLICIES = ("Miner", "AI", "Optimized")
REMOVAL_RATE = 0.10  # optimizer.py default; held fixed across snapshots


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _model_inventory() -> dict[str, Any]:
    names = ("regressor.pkl", "ranker.pkl", "hybrid_calibrator.pkl")
    files = {}
    for name in names:
        path = MODELS_DIR / name
        files[name] = {
            "path": str(path),
            "exists": path.exists(),
            "sha256": _sha256_file(path) if path.exists() else None,
            "size_bytes": path.stat().st_size if path.exists() else None,
        }
    return files


def _parse_captured_at(value: Any) -> datetime:
    ts = pd.to_datetime(value, utc=True)
    if isinstance(ts, pd.Series):
        ts = ts.iloc[0]
    dt = ts.to_pydatetime()
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _fee_stats(df: pd.DataFrame) -> dict[str, Optional[float]]:
    if df.empty or "fee_rate" not in df.columns:
        return {
            "fee_rate_mean": None,
            "fee_rate_median": None,
            "fee_rate_p10": None,
            "fee_rate_p90": None,
        }
    fee = pd.to_numeric(df["fee_rate"], errors="coerce").dropna()
    if fee.empty:
        return {
            "fee_rate_mean": None,
            "fee_rate_median": None,
            "fee_rate_p10": None,
            "fee_rate_p90": None,
        }
    return {
        "fee_rate_mean": float(fee.mean()),
        "fee_rate_median": float(fee.median()),
        "fee_rate_p10": float(fee.quantile(0.10)),
        "fee_rate_p90": float(fee.quantile(0.90)),
    }


def _prepare_raw_snapshot(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    if "txid" not in work.columns:
        work["txid"] = [f"local_{i:08d}" for i in range(len(work))]
    keep = [c for c in SNAPSHOT_COLUMNS if c in work.columns]
    out = work[keep].copy()
    out["txid"] = out["txid"].astype(str)
    return out.reset_index(drop=True)


def _poll_until(state: RollingMempoolState, seconds: float) -> int:
    """Keep using the app's fast-tick poller for `seconds`. Returns polls completed."""
    deadline = time.time() + max(0.0, float(seconds))
    polls = 0
    while time.time() < deadline:
        poll_live_mempool_only(
            state=state,
            poll_limit=LIVE_TICK_POLL_LIMIT,
            fast_tick=True,
        )
        polls += 1
        remaining = deadline - time.time()
        if remaining <= 0:
            break
        time.sleep(min(LIVE_BACKGROUND_POLL_SECONDS, remaining))
    return polls


def collect_snapshots(
    *,
    n_snapshots: int,
    delay_seconds: float,
    snapshots_dir: Path,
    min_pool_size: int,
) -> list[dict[str, Any]]:
    snapshots_dir.mkdir(parents=True, exist_ok=True)
    index_path = snapshots_dir / "snapshots_index.json"

    state = RollingMempoolState()
    print("Bootstrapping local rolling mempool from mempool.space …", flush=True)
    snapshot_df, stats, state = bootstrap_live_pool(
        state=state,
        target_size=max(min_pool_size, MIN_REALISTIC_POOL_SIZE),
        max_rounds=10,
    )
    extra_wait = 20.0 if state.transaction_count() < min_pool_size else 8.0
    print(
        f"Bootstrap pool={state.transaction_count()} "
        f"(network count={stats.get('count', 'n/a')}). "
        f"Growing window for {extra_wait:.0f}s …",
        flush=True,
    )
    _poll_until(state, extra_wait)

    records: list[dict[str, Any]] = []
    for i in range(1, n_snapshots + 1):
        if i > 1:
            print(
                f"Waiting {delay_seconds:.0f}s so the local window can change "
                f"before snapshot {i}/{n_snapshots} …",
                flush=True,
            )
            _poll_until(state, delay_seconds)

        captured_at = _utc_now()
        frame = state.snapshot()
        try:
            net_stats = fetch_mempool_stats()
        except Exception as exc:
            net_stats = {"count": None, "vsize": None, "total_fee": None, "error": str(exc)}

        raw = _prepare_raw_snapshot(frame)
        stamp = captured_at.strftime("%Y%m%d_%H%M%S")
        snapshot_id = f"S{i:02d}_{stamp}"
        parquet_path = snapshots_dir / f"snapshot_{stamp}.parquet"
        meta_path = snapshots_dir / f"snapshot_{stamp}.json"
        raw.to_parquet(parquet_path, index=False)

        fee_stats = _fee_stats(raw)
        local_bytes = float(pd.to_numeric(raw.get("size"), errors="coerce").fillna(0).sum()) if not raw.empty else 0.0
        record = {
            "snapshot_id": snapshot_id,
            "index": i,
            "timestamp_utc": captured_at.isoformat(),
            "parquet_path": str(parquet_path.relative_to(PROJECT_ROOT)),
            "local_pool_count": int(len(raw)),
            "local_pool_bytes": local_bytes,
            "network_mempool_count": net_stats.get("count"),
            "network_vsize": net_stats.get("vsize"),
            "network_total_fee": net_stats.get("total_fee"),
            **fee_stats,
            "rolling_state_count": int(state.transaction_count()),
        }
        meta_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        records.append(record)
        print(
            f"Saved {snapshot_id}: local_n={record['local_pool_count']}, "
            f"local_bytes={local_bytes:.0f}, "
            f"network_count={record['network_mempool_count']}",
            flush=True,
        )

        if len(raw) == 0:
            print("WARNING: empty snapshot — API may have failed.", flush=True)

    index_payload = {
        "created_utc": _utc_now().isoformat(),
        "n_requested": n_snapshots,
        "n_saved": len(records),
        "delay_seconds": delay_seconds,
        "snapshots": records,
    }
    index_path.write_text(json.dumps(index_payload, indent=2), encoding="utf-8")
    return records


def _load_frozen_models() -> tuple[Any, Any, Optional[HybridScoreCalibrator], dict[str, Any]]:
    inventory_before = _model_inventory()
    missing = [name for name, info in inventory_before.items() if not info["exists"]]
    if missing:
        raise FileNotFoundError(f"Required model files missing: {missing}")

    regressor = load_model("regressor.pkl")
    ranker = load_model("ranker.pkl")
    calibrator = HybridScoreCalibrator.load_or_none()
    inventory_after = _model_inventory()
    if inventory_before != inventory_after:
        raise RuntimeError("Model files changed while loading — aborting.")
    return regressor, ranker, calibrator, inventory_before


def _block_metrics(
    block_df: pd.DataFrame,
    *,
    policy: str,
    block_limit_bytes: int,
) -> dict[str, Any]:
    if block_df is None or block_df.empty:
        return {
            "policy": policy,
            "transaction_count": 0,
            "total_size_bytes": 0.0,
            "fill_pct": 0.0,
            "incentive_score": 0.0,
            "predicted_wait_seconds": None,
            "n_with_predicted_wait": 0,
            "build_ok": False,
        }

    total_size = float(calculate_block_size(block_df))
    incentive = float(pd.to_numeric(block_df["fee_rate"], errors="coerce").fillna(0).sum())
    wait_col = "predicted_waittime" if "predicted_waittime" in block_df.columns else None
    if wait_col is None and "waittime" in block_df.columns:
        wait_col = "waittime"
    wait_values = (
        pd.to_numeric(block_df[wait_col], errors="coerce").dropna()
        if wait_col
        else pd.Series(dtype=float)
    )
    return {
        "policy": policy,
        "transaction_count": int(len(block_df)),
        "total_size_bytes": total_size,
        "fill_pct": (total_size / block_limit_bytes) * 100.0 if block_limit_bytes else 0.0,
        "incentive_score": incentive,
        "predicted_wait_seconds": float(wait_values.mean()) if not wait_values.empty else None,
        "n_with_predicted_wait": int(len(wait_values)),
        "build_ok": True,
    }


def evaluate_one_snapshot(
    *,
    record: dict[str, Any],
    regressor: Any,
    ranker: Any,
    calibrator: Optional[HybridScoreCalibrator],
    block_limit_bytes: int,
    model_hashes: dict[str, str],
) -> list[dict[str, Any]]:
    parquet_path = PROJECT_ROOT / record["parquet_path"]
    raw = pd.read_parquet(parquet_path)
    captured_at = _parse_captured_at(record["timestamp_utc"])

    featured = generate_live_features(raw, reference_time=captured_at)
    scored = apply_live_inference(featured, regressor, ranker, MODEL_FEATURES)

    miner_df = build_miner_block(scored, block_size_limit=block_limit_bytes)
    ai_df = build_ai_block(
        scored,
        ranker=ranker,
        features=MODEL_FEATURES,
        block_size_limit=block_limit_bytes,
        rank_weight=HYBRID_RANK_WEIGHT,
        fee_weight=HYBRID_FEE_WEIGHT,
        efficiency_weight=HYBRID_EFFICIENCY_WEIGHT,
        density_weight=HYBRID_DENSITY_WEIGHT,
        latency_weight=HYBRID_LATENCY_WEIGHT,
        calibrator=calibrator,
    )

    opt_error = None
    try:
        opt_df = optimize_miner_with_ranker(
            miner_block=miner_df,
            full_df=scored,
            ranker=ranker,
            features=MODEL_FEATURES,
            block_size_limit=block_limit_bytes,
            removal_rate=REMOVAL_RATE,
            rank_weight=HYBRID_RANK_WEIGHT,
            fee_weight=HYBRID_FEE_WEIGHT,
            efficiency_weight=HYBRID_EFFICIENCY_WEIGHT,
            density_weight=HYBRID_DENSITY_WEIGHT,
            latency_weight=HYBRID_LATENCY_WEIGHT,
            calibrator=calibrator,
        )
    except Exception as exc:
        opt_df = pd.DataFrame()
        opt_error = str(exc)

    hashes_now = {name: _sha256_file(MODELS_DIR / name) for name in model_hashes}
    if hashes_now != model_hashes:
        raise RuntimeError("Model files changed during evaluation — aborting.")

    common = {
        "snapshot_id": record["snapshot_id"],
        "timestamp_utc": record["timestamp_utc"],
        "local_pool_count": record.get("local_pool_count", len(raw)),
        "local_pool_bytes": record.get("local_pool_bytes"),
        "network_mempool_count": record.get("network_mempool_count"),
        "network_vsize": record.get("network_vsize"),
        "block_limit_bytes": int(block_limit_bytes),
        "removal_rate": REMOVAL_RATE,
        "competitive_shrink_applied": False,
        "n_scored": int(len(scored)),
        "regressor_sha256": model_hashes["regressor.pkl"],
        "ranker_sha256": model_hashes["ranker.pkl"],
        "calibrator_sha256": model_hashes["hybrid_calibrator.pkl"],
    }

    rows = []
    for policy, block_df, err in (
        ("Miner", miner_df, None),
        ("AI", ai_df, None),
        ("Optimized", opt_df, opt_error),
    ):
        metrics = _block_metrics(
            block_df,
            policy=policy,
            block_limit_bytes=block_limit_bytes,
        )
        metrics.update(common)
        metrics["error"] = err
        rows.append(metrics)
    return rows


def summarize_results(results: pd.DataFrame) -> pd.DataFrame:
    comparable = [
        "transaction_count",
        "fill_pct",
        "incentive_score",
        "predicted_wait_seconds",
        "total_size_bytes",
    ]
    rows = []
    for policy in POLICIES:
        subset = results.loc[results["policy"] == policy]
        for metric in comparable:
            values = pd.to_numeric(subset[metric], errors="coerce").dropna()
            if values.empty:
                continue
            rows.append(
                {
                    "policy": policy,
                    "metric": metric,
                    "n": int(len(values)),
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                    "min": float(values.min()),
                    "max": float(values.max()),
                }
            )
    return pd.DataFrame(rows)


def _policy_means(summary: pd.DataFrame, metric: str) -> dict[str, float]:
    out = {}
    for _, row in summary.iterrows():
        if row["metric"] == metric:
            out[row["policy"]] = float(row["mean"])
    return out


def _relative_reduction(old: float, new: float) -> Optional[float]:
    if old is None or abs(old) < 1e-12:
        return None
    return ((old - new) / abs(old)) * 100.0


def _relative_increase(old: float, new: float) -> Optional[float]:
    if old is None or abs(old) < 1e-12:
        return None
    return ((new - old) / abs(old)) * 100.0


def write_analysis(
    *,
    results: pd.DataFrame,
    summary: pd.DataFrame,
    output_dir: Path,
    n_snapshots: int,
    block_limit_bytes: int,
    model_files: dict[str, Any],
) -> dict[str, Any]:
    wait_means = _policy_means(summary, "predicted_wait_seconds")
    inc_means = _policy_means(summary, "incentive_score")
    tx_means = _policy_means(summary, "transaction_count")
    fill_means = _policy_means(summary, "fill_pct")

    wide = results.pivot_table(
        index="snapshot_id",
        columns="policy",
        values="predicted_wait_seconds",
        aggfunc="first",
    )
    ai_better_wait = 0
    opt_better_wait = 0
    wait_pairs = []
    if "Miner" in wide.columns:
        for snapshot_id, row in wide.iterrows():
            miner_w = row.get("Miner")
            ai_w = row.get("AI")
            opt_w = row.get("Optimized")
            if pd.notna(miner_w) and pd.notna(ai_w) and ai_w < miner_w:
                ai_better_wait += 1
            if pd.notna(miner_w) and pd.notna(opt_w) and opt_w < miner_w:
                opt_better_wait += 1
            wait_pairs.append(
                {
                    "snapshot_id": snapshot_id,
                    "miner": None if pd.isna(miner_w) else float(miner_w),
                    "ai": None if pd.isna(ai_w) else float(ai_w),
                    "optimized": None if pd.isna(opt_w) else float(opt_w),
                }
            )

    n_complete = int(wide.dropna().shape[0]) if not wide.empty else 0
    analysis = {
        "n_snapshots": n_snapshots,
        "n_complete_wait_rows": n_complete,
        "block_limit_bytes": block_limit_bytes,
        "removal_rate": REMOVAL_RATE,
        "mean_predicted_wait_seconds": wait_means,
        "mean_incentive_score_sum_fee_rate": inc_means,
        "mean_transaction_count": tx_means,
        "mean_fill_pct": fill_means,
        "ai_wait_reduction_vs_miner_pct": _relative_reduction(
            wait_means.get("Miner"), wait_means.get("AI")
        ),
        "optimized_wait_reduction_vs_miner_pct": _relative_reduction(
            wait_means.get("Miner"), wait_means.get("Optimized")
        ),
        "ai_incentive_change_vs_miner_pct": _relative_increase(
            inc_means.get("Miner"), inc_means.get("AI")
        ),
        "optimized_incentive_change_vs_miner_pct": _relative_increase(
            inc_means.get("Miner"), inc_means.get("Optimized")
        ),
        "ai_predicted_wait_lower_than_miner": f"{ai_better_wait} / {n_snapshots}",
        "optimized_predicted_wait_lower_than_miner": f"{opt_better_wait} / {n_snapshots}",
        "ai_better_wait_count": ai_better_wait,
        "optimized_better_wait_count": opt_better_wait,
        "model_files": model_files,
        "efficiency_score_pct_aggregated": False,
        "note": (
            "efficiency_score_pct is snapshot-relative (min-max across the three "
            "policies) and is intentionally not averaged across snapshots."
        ),
        "per_snapshot_predicted_wait": wait_pairs,
    }
    (output_dir / "generalization_analysis.json").write_text(
        json.dumps(analysis, indent=2),
        encoding="utf-8",
    )
    return analysis


def _line_figure(results: pd.DataFrame, y_col: str, y_title: str, title: str) -> go.Figure:
    fig = go.Figure()
    colors = {"Miner": "#fbbf24", "AI": "#22d3ee", "Optimized": "#a855f7"}
    for policy in POLICIES:
        subset = results.loc[results["policy"] == policy].sort_values("timestamp_utc")
        fig.add_trace(
            go.Scatter(
                x=subset["snapshot_id"],
                y=subset[y_col],
                mode="lines+markers",
                name=policy,
                line=dict(color=colors[policy], width=2),
                marker=dict(size=8),
            )
        )
    fig.update_layout(
        template="plotly_white",
        title=title,
        xaxis_title="Snapshot",
        yaxis_title=y_title,
        legend=dict(orientation="h", y=1.08, x=0),
        width=1200,
        height=700,
        font=dict(size=14),
        margin=dict(l=70, r=30, t=80, b=80),
    )
    fig.update_xaxes(tickangle=-25)
    return fig


def _save_png_matplotlib(results: pd.DataFrame, y_col: str, y_title: str, title: str, png_path: Path) -> None:
    import matplotlib.pyplot as plt

    colors = {"Miner": "#d97706", "AI": "#0891b2", "Optimized": "#7c3aed"}
    fig, ax = plt.subplots(figsize=(12, 6.5), dpi=160)
    for policy in POLICIES:
        subset = results.loc[results["policy"] == policy].sort_values("timestamp_utc")
        ax.plot(
            subset["snapshot_id"],
            subset[y_col],
            marker="o",
            linewidth=2,
            label=policy,
            color=colors[policy],
        )
    ax.set_title(title)
    ax.set_xlabel("Snapshot")
    ax.set_ylabel(y_title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(png_path)
    plt.close(fig)


def save_figures(results: pd.DataFrame, output_dir: Path) -> list[Path]:
    written: list[Path] = []
    specs = [
        (
            "predicted_wait_seconds",
            "Model-predicted waiting time (s)",
            "Model-predicted waiting time across local mempool snapshots",
            "predicted_wait_across_snapshots",
        ),
        (
            "incentive_score",
            "Incentive score (sum fee rate)",
            "Incentive score (sum fee rate) across local mempool snapshots",
            "incentive_across_snapshots",
        ),
    ]
    complete = results.dropna(subset=["predicted_wait_seconds"])
    if complete["snapshot_id"].nunique() < 2:
        return written

    for y_col, y_title, title, slug in specs:
        fig = _line_figure(results, y_col, y_title, title)
        html_path = output_dir / f"{slug}.html"
        fig.write_html(str(html_path), include_plotlyjs="cdn")
        written.append(html_path)
        png_path = output_dir / f"{slug}.png"
        try:
            fig.write_image(str(png_path), format="png", width=1200, height=700, scale=2)
            written.append(png_path)
        except Exception:
            try:
                _save_png_matplotlib(results, y_col, y_title, title, png_path)
                written.append(png_path)
            except Exception as exc:
                (output_dir / f"{slug}_export_error.txt").write_text(str(exc), encoding="utf-8")
    return written


def _fmt(value: Optional[float], digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "n/a"
    return f"{value:.{digits}f}"


def _mean_std_line(summary: pd.DataFrame, policy: str, metric: str) -> str:
    match = summary.loc[(summary["policy"] == policy) & (summary["metric"] == metric)]
    if match.empty:
        return f"{policy}: n/a"
    row = match.iloc[0]
    return f"{policy}: {row['mean']:.4f} ± {row['std']:.4f} (min {row['min']:.4f}, max {row['max']:.4f}, n={int(row['n'])})"


def write_findings_markdown(
    *,
    analysis: dict[str, Any],
    summary: pd.DataFrame,
    results: pd.DataFrame,
    output_dir: Path,
) -> Path:
    n = analysis["n_snapshots"]
    timestamps = sorted(results["timestamp_utc"].unique().tolist())
    lines = [
        "# Multi-snapshot generalization findings",
        "",
        "These numbers are computed from `multisnapshot_results.csv`.",
        "Waiting time is **model-predicted**, not on-chain confirmation time.",
        "Incentive is **sum(fee_rate)**, not BTC and not miner revenue.",
        "Snapshots are **local recent transaction windows**, not the full Bitcoin mempool.",
        "",
        f"- Snapshots evaluated: **{n}**",
        f"- Fixed block limit: **{analysis['block_limit_bytes']:,} bytes**",
        f"- Optimizer removal_rate: **{analysis['removal_rate']}** (fixed)",
        f"- Competitive shrink: **not applied**",
        "",
        "## Snapshot timestamps (UTC)",
        "",
    ]
    for ts in timestamps:
        sid = results.loc[results["timestamp_utc"] == ts, "snapshot_id"].iloc[0]
        lines.append(f"- `{sid}`: {ts}")

    lines.extend(
        [
            "",
            "## Mean ± std (across snapshots)",
            "",
            "### Model-predicted waiting time (s)",
            "",
        ]
    )
    for policy in POLICIES:
        lines.append(f"- {_mean_std_line(summary, policy, 'predicted_wait_seconds')}")
    lines.extend(["", "### Incentive score (sum fee rate)", ""])
    for policy in POLICIES:
        lines.append(f"- {_mean_std_line(summary, policy, 'incentive_score')}")
    lines.extend(["", "### Transaction count", ""])
    for policy in POLICIES:
        lines.append(f"- {_mean_std_line(summary, policy, 'transaction_count')}")
    lines.extend(["", "### Fill % (vs fixed byte limit)", ""])
    for policy in POLICIES:
        lines.append(f"- {_mean_std_line(summary, policy, 'fill_pct')}")

    lines.extend(
        [
            "",
            "## Relative differences (from snapshot-mean values)",
            "",
            f"- AI vs Miner predicted-wait reduction: {_fmt(analysis.get('ai_wait_reduction_vs_miner_pct'))}%",
            f"- Optimized vs Miner predicted-wait reduction: {_fmt(analysis.get('optimized_wait_reduction_vs_miner_pct'))}%",
            f"- AI vs Miner incentive change: {_fmt(analysis.get('ai_incentive_change_vs_miner_pct'))}%",
            f"- Optimized vs Miner incentive change: {_fmt(analysis.get('optimized_incentive_change_vs_miner_pct'))}%",
            "",
            "## Per-snapshot predicted-wait comparisons",
            "",
            f"- AI predicted wait < Miner predicted wait: **{analysis['ai_predicted_wait_lower_than_miner']}**",
            f"- Optimized predicted wait < Miner predicted wait: **{analysis['optimized_predicted_wait_lower_than_miner']}**",
            "",
            "`efficiency_score_pct` was **not** averaged across snapshots because it is min-max normalized within each snapshot.",
            "",
        ]
    )
    path = output_dir / "GENERALIZATION_FINDINGS.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def evaluate_snapshots(
    *,
    snapshots_dir: Path,
    output_dir: Path,
    block_limit_bytes: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    index_path = snapshots_dir / "snapshots_index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"No snapshot index at {index_path}. Run collect first.")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    records = index.get("snapshots") or []
    if not records:
        raise RuntimeError("Snapshot index is empty.")

    output_dir.mkdir(parents=True, exist_ok=True)
    regressor, ranker, calibrator, inventory = _load_frozen_models()
    model_hashes = {
        name: info["sha256"]
        for name, info in inventory.items()
        if info.get("sha256")
    }

    experiment_meta = {
        "started_utc": _utc_now().isoformat(),
        "block_limit_bytes": int(block_limit_bytes),
        "removal_rate": REMOVAL_RATE,
        "hybrid_weights": {
            "HYBRID_FEE_WEIGHT": HYBRID_FEE_WEIGHT,
            "HYBRID_EFFICIENCY_WEIGHT": HYBRID_EFFICIENCY_WEIGHT,
            "HYBRID_DENSITY_WEIGHT": HYBRID_DENSITY_WEIGHT,
            "HYBRID_RANK_WEIGHT": HYBRID_RANK_WEIGHT,
            "HYBRID_UTILIZATION_WEIGHT": HYBRID_UTILIZATION_WEIGHT,
            "HYBRID_LATENCY_BONUS_WEIGHT": HYBRID_LATENCY_BONUS_WEIGHT,
            "HYBRID_LATENCY_WEIGHT": HYBRID_LATENCY_WEIGHT,
        },
        "feature_list": list(MODEL_FEATURES),
        "model_files": inventory,
        "fit_called": False,
        "competitive_shrink_applied": False,
        "n_snapshots": len(records),
    }

    all_rows: list[dict[str, Any]] = []
    for record in records:
        print(f"Evaluating {record['snapshot_id']} (n={record.get('local_pool_count')}) …", flush=True)
        all_rows.extend(
            evaluate_one_snapshot(
                record=record,
                regressor=regressor,
                ranker=ranker,
                calibrator=calibrator,
                block_limit_bytes=block_limit_bytes,
                model_hashes=model_hashes,
            )
        )

    hashes_end = {name: _sha256_file(MODELS_DIR / name) for name in model_hashes}
    if hashes_end != model_hashes:
        raise RuntimeError("Model files changed after evaluation.")
    experiment_meta["ended_utc"] = _utc_now().isoformat()
    experiment_meta["model_hashes_unchanged"] = True

    results = pd.DataFrame(all_rows)
    summary = summarize_results(results)
    results_path = output_dir / "multisnapshot_results.csv"
    summary_path = output_dir / "multisnapshot_summary.csv"
    results.to_csv(results_path, index=False)
    summary.to_csv(summary_path, index=False)

    analysis = write_analysis(
        results=results,
        summary=summary,
        output_dir=output_dir,
        n_snapshots=len(records),
        block_limit_bytes=block_limit_bytes,
        model_files=inventory,
    )
    write_findings_markdown(
        analysis=analysis,
        summary=summary,
        results=results,
        output_dir=output_dir,
    )
    figures = save_figures(results, output_dir)
    experiment_meta["outputs"] = {
        "results_csv": str(results_path.relative_to(PROJECT_ROOT)),
        "summary_csv": str(summary_path.relative_to(PROJECT_ROOT)),
        "figures": [str(p.relative_to(PROJECT_ROOT)) for p in figures],
    }
    (output_dir / "experiment_meta.json").write_text(
        json.dumps(experiment_meta, indent=2),
        encoding="utf-8",
    )
    return results, summary, analysis


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-snapshot generalization evaluation")
    parser.add_argument(
        "--mode",
        choices=("collect", "evaluate", "run"),
        default="run",
        help="collect snapshots, evaluate existing snapshots, or both",
    )
    parser.add_argument("--n-snapshots", type=int, default=8)
    parser.add_argument("--delay-seconds", type=float, default=75.0)
    parser.add_argument("--block-limit", type=int, default=BLOCK_SIZE_LIMIT)
    parser.add_argument("--min-pool-size", type=int, default=400)
    parser.add_argument(
        "--snapshots-dir",
        type=Path,
        default=PROJECT_ROOT / "snapshots",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "experiment_outputs",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    snapshots_dir = args.snapshots_dir
    output_dir = args.output_dir
    if not snapshots_dir.is_absolute():
        snapshots_dir = PROJECT_ROOT / snapshots_dir
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir

    if args.mode in ("collect", "run"):
        collect_snapshots(
            n_snapshots=args.n_snapshots,
            delay_seconds=args.delay_seconds,
            snapshots_dir=snapshots_dir,
            min_pool_size=args.min_pool_size,
        )
    if args.mode in ("evaluate", "run"):
        results, summary, analysis = evaluate_snapshots(
            snapshots_dir=snapshots_dir,
            output_dir=output_dir,
            block_limit_bytes=args.block_limit,
        )
        print("\n=== Results written ===", flush=True)
        print(output_dir / "multisnapshot_results.csv", flush=True)
        print(output_dir / "multisnapshot_summary.csv", flush=True)
        print("\nMean predicted wait (s):", analysis.get("mean_predicted_wait_seconds"), flush=True)
        print("Mean incentive (sum fee_rate):", analysis.get("mean_incentive_score_sum_fee_rate"), flush=True)
        print(
            "AI wait < Miner:",
            analysis.get("ai_predicted_wait_lower_than_miner"),
            flush=True,
        )


if __name__ == "__main__":
    main()
