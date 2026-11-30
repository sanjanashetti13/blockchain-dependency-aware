"""Centralized configuration and constants for blockchain_ai."""

import os
from pathlib import Path


# Base directories
PROJECT_ROOT = Path(__file__).resolve().parent
DATASETS_DIR = PROJECT_ROOT / "datasets"
MODELS_DIR = PROJECT_ROOT / "saved_models"
# Corrected artifacts only. Live inference stays on the legacy models until a
# version is explicitly selected and its schema has been checked.
CORRECTED_MODEL_DIR = MODELS_DIR / "v2"
ACTIVE_MODEL_VERSION = os.environ.get("BLOCKCHAIN_AI_MODEL_VERSION", "legacy")
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"


# Default data paths (datasets/ first, then legacy project root)
_LEGACY_MEMPOOL_DATASET = PROJECT_ROOT.parent / "bitcoin_data.parquet"
_LEGACY_BLOCK_DATASET = PROJECT_ROOT.parent / "updated_dataset3.csv"

DEFAULT_MEMPOOL_DATASET = (
    DATASETS_DIR / "bitcoin_data.parquet"
    if (DATASETS_DIR / "bitcoin_data.parquet").exists()
    else _LEGACY_MEMPOOL_DATASET
)
DEFAULT_BLOCK_DATASET = (
    DATASETS_DIR / "updated_dataset3.csv"
    if (DATASETS_DIR / "updated_dataset3.csv").exists()
    else _LEGACY_BLOCK_DATASET
)


# Core blockchain simulation constants
BLOCK_SIZE_LIMIT = 1_000_000
# When total mempool bytes fit in one block, cap block fill so strategies diverge.
BLOCK_FULL_POOL_RATIO = 0.85
BLOCK_CONSTRAINED_FILL_TARGET = 0.70
BLOCK_CONSTRAINED_MIN_LIMIT = 8_000
# Default block size shown in UI (bytes); user can change before building chains.
DEFAULT_USER_BLOCK_SIZE_BYTES = BLOCK_SIZE_LIMIT
MIN_USER_BLOCK_SIZE_BYTES = 1

# Sequential block engine defaults
SEQUENTIAL_MIN_TX_THRESHOLD = 1
SEQUENTIAL_MAX_BLOCKS = 500


# Minimal columns loaded from large parquet files (reduces memory)
PREPROCESS_PARQUET_COLUMNS = [
    "found_at",
    "mined_at",
    "fee_rate",
    "fee_rate_original",
    "size",
    "size_original",
    "weight",
    "weight_original",
]

# Reproducibility and sampling
RANDOM_STATE = 42
TOP_SAMPLE_SIZE = 30_000
MID_SAMPLE_SIZE = 30_000
LOW_SAMPLE_SIZE = 40_000
TOP_BUCKET_RATIO = 0.30
MID_BUCKET_RATIO = 0.60


# Canonical model feature list used in notebook pipeline
MODEL_FEATURES = [
    "fee_rate",
    "size",
    "weight",
    "arrival_rank",
    "mempool_density",
    "fee_rank",
    "fee_per_weight",
    "tx_age_seconds",
    "urgency_score",
    "higher_fee_competitor_count",
    "fee_gap_to_pool_max",
    "relative_age_percentile",
]

# Feature groups for importance / diagnostics
FEE_DERIVED_FEATURES = [
    "fee_rate",
    "fee_rank",
    "fee_per_weight",
    "fee_gap_to_pool_max",
]
NON_FEE_MODEL_FEATURES = [f for f in MODEL_FEATURES if f not in FEE_DERIVED_FEATURES]
FEE_EPSILON = 1e-6
RANKER_FEE_DOMINANCE_WARNING_PCT = 70.0
FEATURE_IMPORTANCE_TOP_N = 10


# Hybrid block-selection scoring weights (economics-first; latency is secondary)
# Positive terms renormalize to 1.0; latency applied as capped bonus (see scoring.py).
HYBRID_FEE_WEIGHT = 0.42          # economic value (fee rate)
HYBRID_EFFICIENCY_WEIGHT = 0.16     # fee per weight
HYBRID_DENSITY_WEIGHT = 0.10        # fee per byte
HYBRID_RANK_WEIGHT = 0.17           # ML rank
HYBRID_UTILIZATION_WEIGHT = 0.15    # byte packing (1/size)
HYBRID_LATENCY_BONUS_WEIGHT = 0.10  # low-latency bonus (not a dominant penalty)
HYBRID_LATENCY_WEIGHT = 0.0         # legacy subtract path; keep 0 for economic mode
HYBRID_SCORE_COL = "final_score"
TX_DENSITY_SCORE_COL = "tx_density_score"
HYBRID_CALIBRATOR_FILENAME = "hybrid_calibrator.pkl"
# Hybrid scoring controls
HYBRID_LATENCY_CLIP_PERCENTILE = 0.95
DEBUG_HYBRID_SCORING = True
MAX_LATENCY_MULTIPLIER = 2.5

# AI selection realism controls (fee floor; no latency-exception leakage)
MIN_AI_FEE_RATE_PERCENTILE = 0.05
AI_HIGH_SCORE_PERCENTILE = 0.92
# AI acceptance vs miner baseline
AI_MIN_INCENTIVE_RETENTION = 0.95
AI_MIN_FILL_RETENTION = 0.98

# Optimizer miner-preservation controls
OPTIMIZER_MAX_REPLACEMENT_PCT = 0.20
OPTIMIZER_MIN_MINER_OVERLAP_PCT = 0.70
MINER_PROFIT_RETENTION_RATIO = 0.92
MIN_FILL_RETENTION_RATIO = 0.97
MIN_QUALITY_GAIN_FOR_DEGRADATION = 0.05
# Stricter optimized-block preservation (miner + AI improvements)
OPTIMIZER_MIN_FILL_RETENTION_RATIO = 0.98
OPTIMIZER_MIN_INCENTIVE_RETENTION_RATIO = 0.98
OPTIMIZER_MIN_THROUGHPUT_RETENTION_RATIO = 1.0
OPTIMIZER_MIN_ECONOMIC_EFFICIENCY_RETENTION = 1.0
OPTIMIZER_MIN_QUALITY_VS_MINER = True
OPTIMIZER_SUBSTANTIAL_LATENCY_GAIN_PCT = 15.0
# AI vs miner diagnostic warning thresholds (display only)
AI_WARN_THROUGHPUT_RETENTION = 0.90
AI_WARN_FILL_RETENTION = 0.95
AI_WARN_INCENTIVE_RETENTION = 0.90

# Live mempool ingestion (mempool.space REST)
MEMPOOL_API_BASE = "https://blockstream.info/api"
MEMPOOL_API_FALLBACKS = (
    "https://mempool.space/api",
    "https://mempool.emzy.de/api",
    "https://mempool.bisq.services/api",
)
MEMPOOL_WS_URL = "wss://mempool.space/api/v1/ws"
MEMPOOL_WS_URLS = (
    "wss://mempool.space/api/v1/ws",
    "wss://mempool.emzy.de/api/v1/ws",
)
LIVE_POLL_INTERVAL_SECONDS = 0.5
LIVE_RECENT_TX_LIMIT = 80
LIVE_TICK_POLL_LIMIT = 80
LIVE_BACKGROUND_POLL_SECONDS = 0.6
LIVE_UI_TICKER_SECONDS = 1.0
LIVE_TABLE_REFRESH_SECONDS = 2.0
LIVE_ML_INGEST_INTERVAL_SECONDS = 60.0
LIVE_BOOTSTRAP_POLL_LIMIT = 200
LIVE_HUB_BOOTSTRAP_WORKERS = 4
LIVE_HUB_BOOTSTRAP_BATCH = 48
LIVE_HUB_TARGET_POOL = 100_000
# Optional historical seed (off — app uses live mempool.space API only).
INITIAL_MEMPOOL_TRANSACTIONS = 1_000_000
SEED_MEMPOOL_FROM_DATASET = False
SEED_MEMPOOL_CACHE_PATH = DATASETS_DIR / "seed_mempool_1m.parquet"
SEED_INFERENCE_BATCH_SIZE = 50_000

LIVE_MAX_ROLLING_TRANSACTIONS = 100_000
# Fast path: use summary fields from /mempool/recent (no per-tx /tx calls).
LIVE_ENRICH_TRANSACTIONS = False
LIVE_TX_ENRICH_CAP = 30
LIVE_BOOTSTRAP_TX_ENRICH_CAP = 250
LIVE_BOOTSTRAP_PARALLEL_WORKERS = 24
LIVE_TXID_CACHE_SECONDS = 900
LIVE_INITIAL_POOL_TARGET = 800
LIVE_BOOTSTRAP_EXTRA_POLLS = 6
LIVE_ONGOING_TX_ENRICH_CAP = 40
# Bounded GET /tx/{txid}/status checks during freeze. Not a confirmation sweep of the mempool.
CONFIRMATION_LOOKUP_LIMIT = 800
CONFIRMATION_LOOKUP_BUDGET_SECONDS = 30
CONFIRMATION_LOOKUP_WORKERS = 4
# Full-body fetches during freeze for rows whose stored inputs are missing or lack a parent id.
INPUT_ENRICH_LIMIT = 160
INPUT_ENRICH_BUDGET_SECONDS = 25
INPUT_ENRICH_WORKERS = 4
PARENT_STATUS_CACHE_PATH = PROJECT_ROOT / "experiment_outputs" / "parent_status_cache.json"
PARENT_STATUS_CONFIRMED_TTL_SECONDS = 24 * 60 * 60
PARENT_STATUS_UNCONFIRMED_TTL_SECONDS = 6 * 60 * 60
# Recompute global rank features at most this often (keeps UI responsive).
LIVE_FEATURE_RECOMPUTE_SECONDS = 2
MIN_REALISTIC_POOL_SIZE = 250
LIVE_MAX_BLOCKS_PER_CYCLE = 5
LIVE_SEQUENTIAL_STRATEGY = "ai"

# Automatic comparison cycle (FastAPI). One shared prototype budget for Miner, AI, and Optimized.
# This is not Bitcoin's 4,000,000 weight-unit consensus limit.
LIVE_CYCLE_INTERVAL_SECONDS = 15.0
LIVE_CYCLE_HISTORY_LIMIT = 24
LIVE_CYCLE_BLOCK_LIMIT = BLOCK_SIZE_LIMIT

# Live feature drift diagnostics/stabilization
LIVE_FEATURE_DIAGNOSTICS = True
LIVE_FEATURE_EW_ALPHA = 0.15
LIVE_DRIFT_WARN_ZSCORE = 2.5
TRAINING_REFERENCE_STATS_PATH = MODELS_DIR / "model_metadata.json"

# Ranker grouping strategy for formal training pipeline
GROUPING_STRATEGY = "time_window"  # one_of: time_window, fixed_chunk, full_dataset
GROUP_TIME_WINDOW_SECONDS = 300
GROUP_FIXED_CHUNK_SIZE = 512
TRAIN_TEST_SPLIT_RATIO = 0.2
