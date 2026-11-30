"""Record live observations now and attach outcomes only when they are observed.

An unknown transaction is not a failure. Confirmation and censoring are written
only when the caller supplies an observed event.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd

OBSERVATION_FIELDS = ("txid", "found_at", "fee_rate", "size", "weight")


class OutcomeLogError(ValueError):
    """The outcome event is not an observed confirmation or an explicit censoring."""


def _stamp(value: datetime | str) -> str:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.isoformat()
    return str(value)


class OutcomeLog:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def record_observation(self, observed_at: datetime | str, rows: pd.DataFrame) -> int:
        missing = [column for column in OBSERVATION_FIELDS if column not in rows.columns]
        if missing:
            raise OutcomeLogError(f"Observation is missing {missing}.")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        wrote = 0
        with self.path.open("a", encoding="utf-8") as handle:
            for record in rows[list(OBSERVATION_FIELDS)].to_dict(orient="records"):
                payload = {
                    "event": "observation",
                    "observed_at": _stamp(observed_at),
                    "txid": str(record["txid"]),
                    "found_at": _stamp(record["found_at"]) if not isinstance(record["found_at"], str) else str(record["found_at"]),
                    "fee_rate": float(record["fee_rate"]),
                    "size": float(record["size"]),
                    "weight": float(record["weight"]),
                    "label_status": "unknown",
                }
                handle.write(json.dumps(payload) + "\n")
                wrote += 1
        return wrote

    def record_outcome(
        self,
        txid: str,
        observed_at: datetime | str,
        *,
        status: str,
        confirmed_at: datetime | str | None = None,
        reason: str | None = None,
    ) -> None:
        if status == "confirmed":
            if confirmed_at is None:
                raise OutcomeLogError("A confirmed outcome requires the observed confirmation time.")
            payload = {
                "event": "outcome",
                "txid": txid,
                "observed_at": _stamp(observed_at),
                "status": "confirmed",
                "confirmed_at": _stamp(confirmed_at),
            }
        elif status == "censored":
            if not reason:
                raise OutcomeLogError("A censored outcome requires an explicit reason. Unknown is not a failure.")
            payload = {
                "event": "outcome",
                "txid": txid,
                "observed_at": _stamp(observed_at),
                "status": "censored",
                "reason": reason,
            }
        else:
            raise OutcomeLogError(
                f"Status {status!r} is not allowed. Use 'confirmed' or 'censored'. "
                "Do not label an unseen outcome as a failure."
            )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload) + "\n")

    def read(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]


def observation_frame(rows: Iterable[dict]) -> pd.DataFrame:
    return pd.DataFrame(list(rows))


def record_enabled_observation(observed_at: datetime | str, frame: pd.DataFrame) -> int | None:
    """Append one observation batch only when BLOCKCHAIN_AI_OUTCOME_LOG is set.

    The default is off. A missing path writes nothing and does not invent labels.
    """
    configured = os.environ.get("BLOCKCHAIN_AI_OUTCOME_LOG", "").strip()
    if not configured:
        return None
    return OutcomeLog(Path(configured)).record_observation(observed_at, frame)
