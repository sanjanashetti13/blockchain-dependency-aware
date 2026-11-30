"""Import MemoryPool.sql into the local SQLite cache. Does not modify the SQL file."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset_import import DEFAULT_SQL, cache_dir, import_sql


def main() -> None:
    if not DEFAULT_SQL.is_file():
        raise SystemExit(f"SQL file is missing: {DEFAULT_SQL}")
    manifest = import_sql(DEFAULT_SQL, cache_dir())
    print(
        "imported",
        manifest.get("imported_transactions"),
        "duplicates",
        manifest.get("duplicate_txhash"),
        "fee_rejected",
        manifest.get("fee_rejected"),
        "time",
        manifest.get("entry_time_min"),
        manifest.get("entry_time_max"),
        flush=True,
    )


if __name__ == "__main__":
    main()
