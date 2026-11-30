"""One ordered feature contract for leakage-safe training and inference.

Selecting columns by this order is mandatory. A different list, a forbidden
input, a non-numeric value, or a missing value is an error. Nothing is imputed.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from leakage_safe import SAFE_MODEL_FEATURES

FORBIDDEN_MODEL_INPUTS = frozenset(
    {
        "mined_at",
        "target",
        "waittime",
        "confirmation_delay_seconds",
        "tx_age_seconds",
        "urgency_score",
        "relative_age_percentile",
        "arrival_rank",
        "mempool_density",
    }
)


class FeatureSchemaError(ValueError):
    """The frame cannot be passed to the requested model schema."""


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    unit: str
    transform: str


@dataclass(frozen=True)
class FeatureSchema:
    version: str
    validated_for_live_inference: bool
    target: str
    features: tuple[FeatureSpec, ...]

    @property
    def names(self) -> list[str]:
        return [feature.name for feature in self.features]


V2_FEATURE_SCHEMA = FeatureSchema(
    version="v2",
    validated_for_live_inference=False,
    target=(
        "log1p(mined_at - found_at) in seconds, delay from first observation "
        "for transactions observed to confirm. Not remaining time at a later snapshot."
    ),
    features=(
        FeatureSpec("fee_rate", "source fee_rate column; seed file matches fee_rate_original", "numeric, unchanged"),
        FeatureSpec("size", "dataset size column, not size_original and not proven virtual size", "numeric, unchanged"),
        FeatureSpec("weight", "dataset weight column, not weight_original", "numeric, unchanged"),
        FeatureSpec("fee_per_weight", "fee_rate / weight when weight > 0", "division"),
        FeatureSpec("pending_count", "count of transactions pending at found_at, including this row", "point-in-time count"),
        FeatureSpec("fee_rank", "average percentile of fee_rate inside that pending pool", "pandas rank(pct=True)"),
        FeatureSpec("higher_fee_competitor_count", "pending rows with a strictly higher fee_rate", "count"),
        FeatureSpec("fee_gap_to_pool_max", "pending-pool maximum fee_rate minus this fee_rate", "difference"),
    ),
)


def assert_feature_list(names: list[str], schema: FeatureSchema = V2_FEATURE_SCHEMA) -> None:
    if list(names) != schema.names:
        raise FeatureSchemaError(
            f"Schema {schema.version} requires {schema.names} in that order. Received {list(names)}."
        )
    forbidden = [name for name in names if name in FORBIDDEN_MODEL_INPUTS]
    if forbidden:
        raise FeatureSchemaError(f"Schema {schema.version} rejects forbidden inputs: {forbidden}.")
    if schema.names != list(SAFE_MODEL_FEATURES):
        raise FeatureSchemaError("The v2 schema drifted from SAFE_MODEL_FEATURES.")


def require_model_inputs(
    df: pd.DataFrame,
    names: list[str] | tuple[str, ...],
    schema: FeatureSchema = V2_FEATURE_SCHEMA,
) -> pd.DataFrame:
    """Return a float frame in schema order, or raise FeatureSchemaError."""
    assert_feature_list(list(names), schema)
    missing = [name for name in schema.names if name not in df.columns]
    if missing:
        raise FeatureSchemaError(f"Missing features for schema {schema.version}: {missing}.")
    out = pd.DataFrame(index=df.index)
    for name in schema.names:
        numeric = pd.to_numeric(df[name], errors="coerce")
        invalid = numeric.isna() & df[name].notna()
        if bool(invalid.any()):
            raise FeatureSchemaError(f"{name} contains a non-numeric value. This schema does not coerce text into a feature.")
        if bool(numeric.isna().any()):
            raise FeatureSchemaError(f"{name} contains a missing value. This schema does not impute.")
        out[name] = numeric.astype(float)
    return out
