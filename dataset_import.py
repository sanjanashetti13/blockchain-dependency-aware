"""Import the local SQL Server mempool dump without executing it.

The original ``MemoryPool.sql`` file is read only. Rows are stored in a
separate SQLite cache. A missing parent is not treated as confirmed.
"""

from __future__ import annotations

import json
import os
import pickle
import sqlite3
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterator, Optional

import pandas as pd


ROOT = Path(__file__).resolve().parent
DEFAULT_SQL = ROOT / "bitcoin_mempool_dataset" / "Bitcoin memory pool transaction dataset" / "MemoryPool.sql"
DATASET_LABEL = "Historical Dataset — Not Live Bitcoin Mempool Data"
FULL_POOL_LABEL = (
    "Historical Dataset Pool — Not Live Mempool Data and Not Necessarily One Historical Snapshot"
)
DATASET_NAME = "Bitcoin memory pool transaction dataset"
DATASET_DISPLAY_NAME = "Bitcoin Memory Pool Transaction Dataset"
DATASET_AUTHORS = "Zening Zhao and Jinsong Wang"
DATASET_SOURCE_URL = "https://data.mendeley.com/datasets/t2x25md2pj/1"
DATASET_SOURCE_FILE = "MemoryPool.sql"
SOURCE_NOTE = (
    "IEEE DataPort DOI 10.21227/m3hn-d118, Zening Zhao and Jinsong Wang. "
    "The copy in this project did not include a licence file. "
    "Mendeley record: https://data.mendeley.com/datasets/t2x25md2pj/1."
)
COLUMNS = (
    "txhash",
    "fees_base",
    "fees_modified",
    "fees_ancestor",
    "fees_descendant",
    "vsize",
    "weight",
    "fee",
    "modifiedfee",
    "time",
    "height",
    "descendantcount",
    "descendantsize",
    "descendantfees",
    "ancestorcount",
    "ancestorsize",
    "ancestorfees",
    "wtxid",
    "depends",
    "spentby",
    "bip125_replaceable",
    "unbroadcast",
    "de_txid",
    "de_hash",
    "de_version",
    "de_size",
    "de_vsize",
    "de_weight",
    "de_locktime",
    "de_vin",
    "de_vout",
)


class DatasetNotImported(FileNotFoundError):
    """The SQLite cache has not been built."""


def cache_dir() -> Path:
    override = os.environ.get("BLOCKCHAIN_AI_DATASET_CACHE")
    if override:
        return Path(override)
    return ROOT / "data" / "bitcoin_mempool_2021"


def count_imported_rows(directory: Optional[Path] = None) -> int:
    """Return the row count stored in the SQLite cache.

    The count is ``SELECT COUNT(*) FROM transactions``. It is not taken from
    the manifest and it is not a fixed constant.
    """
    database_path, _manifest_path = cache_paths(directory)
    if not database_path.is_file():
        raise DatasetNotImported(
            "The dataset cache is not imported. Run python -u scripts/import_mempool_dataset.py"
        )
    connection = sqlite3.connect(database_path)
    try:
        row = connection.execute("SELECT COUNT(*) FROM transactions").fetchone()
    finally:
        connection.close()
    if row is None or row[0] is None:
        raise DatasetNotImported("The dataset cache has no transactions table.")
    return int(row[0])


def cache_paths(directory: Optional[Path] = None, limit: Optional[int] = None) -> tuple[Path, Path]:
    base = directory or cache_dir()
    if limit is None:
        return base / "mempool.sqlite", base / "manifest.json"
    return base / f"mempool.limit{int(limit)}.sqlite", base / f"manifest.limit{int(limit)}.json"


def open_sql(path: Path):
    with path.open("rb") as handle:
        bom = handle.read(4)
    if bom.startswith(b"\xff\xfe"):
        return path.open("r", encoding="utf-16")
    if bom.startswith(b"\xfe\xff"):
        return path.open("r", encoding="utf-16-be")
    return path.open("r", encoding="utf-8-sig")


def parse_insert_values(line: str) -> Optional[list[Any]]:
    """Parse one SQL Server ``INSERT ... VALUES (...)`` list.

    Strings use doubled single quotes. ``NULL`` and numbers stay as text so
    fee conversion can use ``Decimal`` instead of binary float.
    """
    marker = "VALUES ("
    start = line.find(marker)
    if start < 0:
        return None
    index = start + len(marker)
    values: list[Any] = []
    length = len(line)
    while index < length:
        while index < length and line[index] in " \t\r\n":
            index += 1
        if index >= length or line[index] == ")":
            break
        if line.startswith("NULL", index) and (index + 4 >= length or line[index + 4] in ",)"):
            values.append(None)
            index += 4
        elif line.startswith("N'", index) or line[index] == "'":
            if line.startswith("N'", index):
                index += 2
            else:
                index += 1
            characters: list[str] = []
            while index < length:
                if line[index] == "'":
                    if index + 1 < length and line[index + 1] == "'":
                        characters.append("'")
                        index += 2
                        continue
                    index += 1
                    break
                characters.append(line[index])
                index += 1
            values.append("".join(characters))
        else:
            end = index
            while end < length and line[end] not in ",)":
                end += 1
            values.append(line[index:end].strip())
            index = end
        while index < length and line[index] in " \t\r\n":
            index += 1
        if index < length and line[index] == ",":
            index += 1
    return values


def btc_text_to_satoshis(token: Optional[str]) -> tuple[Optional[int], str]:
    """Convert a BTC decimal string to integer satoshis.

    A value that is not within a micro-satoshi of an integer is rejected.
    It is not rounded into a nearby fee.
    """
    if token is None or token == "":
        return None, "Fee text is absent."
    try:
        btc = Decimal(str(token))
    except (InvalidOperation, ValueError):
        return None, "Fee text is not a decimal number."
    sats = btc * Decimal("100000000")
    nearest = sats.to_integral_value()
    if abs(sats - nearest) > Decimal("0.000001"):
        return None, "Fee is not an integer number of satoshis."
    if nearest < 0:
        return None, "Fee is negative."
    return int(nearest), "Converted from BTC at 100000000 satoshis per bitcoin."


def _integer(token: Optional[str]) -> Optional[int]:
    if token is None or token == "":
        return None
    try:
        number = Decimal(str(token))
    except (InvalidOperation, ValueError):
        return None
    if number != number.to_integral_value():
        return None
    return int(number)


def _fee_satoshis(values: list[Any]) -> tuple[Optional[int], str]:
    """Use the BTC ``fee`` field, checked against integer descendant fees.

    ``descendantfees`` is satoshis in this dump when ``descendantcount`` is 1.
    A disagreement leaves the fee unknown instead of choosing one silently.
    """
    sats, note = btc_text_to_satoshis(values[7])
    descendant_count = _integer(values[11])
    descendant_fees = _integer(values[13])
    if sats is None:
        return None, note
    if descendant_count == 1 and descendant_fees is not None and descendant_fees != sats:
        return None, "BTC fee and descendantfees disagree, so the fee was not chosen."
    return sats, note


def input_refs_for_row(
    vin_json: Optional[str],
    depends_json: Optional[str],
    present: set[str],
) -> tuple[Optional[list[dict[str, Any]]], Optional[str]]:
    """Build observed parent refs from ``de_vin`` and Bitcoin Core ``depends``.

    A parent that is present in the loaded rows stays unconfirmed. ``depends``
    lists unconfirmed mempool parents. A parent that is absent from this load
    and absent from that list is marked confirmed from that source field.
    A parent that ``depends`` names but this load does not contain stays
    unconfirmed. A missing ``depends`` value is not confirmation.
    """
    if vin_json is None:
        return None, "Transaction inputs are absent."
    try:
        vins = json.loads(vin_json)
    except json.JSONDecodeError:
        return None, "Transaction inputs are not valid JSON."
    if not isinstance(vins, list):
        return None, "Transaction inputs are not a list."
    depends: Optional[set[str]]
    if depends_json is None:
        depends = None
    else:
        try:
            parsed = json.loads(depends_json)
        except json.JSONDecodeError:
            return None, "depends is not valid JSON."
        if not isinstance(parsed, list):
            return None, "depends is not a list."
        depends = {str(item).lower() for item in parsed}
    refs: list[dict[str, Any]] = []
    for vin in vins:
        if not isinstance(vin, dict):
            return None, "An input entry is not an object."
        if "coinbase" in vin:
            refs.append({"kind": "coinbase"})
            continue
        parent = vin.get("txid")
        vout = vin.get("vout")
        if not isinstance(parent, str) or not isinstance(vout, int) or isinstance(vout, bool):
            return None, "An input does not name a parent transaction and integer output."
        parent = parent.lower()
        if parent in present:
            refs.append({
                "kind": "parent",
                "txid": parent,
                "vout": vout,
                "confirmed": False,
            })
            continue
        if depends is not None and parent not in depends:
            refs.append({
                "kind": "parent",
                "txid": parent,
                "vout": vout,
                "confirmed": True,
                "confirmation_source": "bitcoin_core_depends_omitted",
            })
            continue
        refs.append({
            "kind": "parent",
            "txid": parent,
            "vout": vout,
            "confirmed": False,
            "lookup_state": "named_by_depends_but_absent" if depends is not None else "depends_absent",
        })
    return refs, None


def import_sql(
    source: Path,
    directory: Path,
    *,
    limit: Optional[int] = None,
) -> dict[str, Any]:
    """Load INSERT rows into a new SQLite file. Repeat calls reuse a complete cache."""
    source = Path(source)
    directory = Path(directory)
    database_path, manifest_path = cache_paths(directory, limit)
    source_stat = source.stat()
    existing = _read_manifest(manifest_path)
    if (
        existing
        and existing.get("status") == "complete"
        and existing.get("source_bytes") == source_stat.st_size
        and existing.get("limit") == limit
        and database_path.is_file()
    ):
        return existing
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / "mempool.importing.sqlite"
    if temporary.exists():
        temporary.unlink()
    connection = sqlite3.connect(temporary)
    try:
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        connection.execute(
            """
            CREATE TABLE transactions (
                txhash TEXT PRIMARY KEY,
                fee_satoshis INTEGER,
                fee_note TEXT,
                vsize INTEGER,
                weight INTEGER,
                serialized_size INTEGER,
                time_unix INTEGER,
                height INTEGER,
                descendantcount INTEGER,
                descendantfees INTEGER,
                ancestorcount INTEGER,
                ancestorfees INTEGER,
                depends_json TEXT,
                vin_json TEXT,
                wtxid TEXT,
                de_txid TEXT,
                bip125 INTEGER,
                row_order INTEGER NOT NULL
            )
            """
        )
        inserted = 0
        duplicate_txhash = 0
        skipped_rows = 0
        fee_rejected = 0
        fee_checked_against_descendant = 0
        fee_descendant_agreed = 0
        fee_descendant_disagreed = 0
        txid_disagreements = 0
        time_min = None
        time_max = None
        ordinal = 0
        batch: list[tuple] = []
        for values in _iter_value_rows(source, limit=limit):
            if len(values) != len(COLUMNS):
                skipped_rows += 1
                continue
            txhash = str(values[0] or "").lower()
            if len(txhash) != 64:
                skipped_rows += 1
                continue
            sats, note = _fee_satoshis(values)
            if sats is None:
                fee_rejected += 1
            raw_sats, _raw_note = btc_text_to_satoshis(values[7])
            descendant_count = _integer(values[11])
            descendant_fees = _integer(values[13])
            if descendant_count == 1 and descendant_fees is not None and raw_sats is not None:
                fee_checked_against_descendant += 1
                if descendant_fees == raw_sats:
                    fee_descendant_agreed += 1
                else:
                    fee_descendant_disagreed += 1
            de_txid = None if values[22] is None else str(values[22]).lower()
            if de_txid and de_txid != txhash:
                txid_disagreements += 1
            time_unix = _integer(values[9])
            if time_unix is not None:
                time_min = time_unix if time_min is None else min(time_min, time_unix)
                time_max = time_unix if time_max is None else max(time_max, time_unix)
            batch.append((
                txhash,
                sats,
                note,
                _integer(values[5]),
                _integer(values[6]),
                _integer(values[25]),
                time_unix,
                _integer(values[10]),
                descendant_count,
                descendant_fees,
                _integer(values[14]),
                _integer(values[16]),
                values[18],
                values[29],
                None if values[17] is None else str(values[17]).lower(),
                de_txid,
                _integer(values[21]),
                ordinal,
            ))
            ordinal += 1
            if len(batch) >= 1000:
                inserted, duplicate_txhash = _flush(connection, batch, inserted, duplicate_txhash)
                batch.clear()
        if batch:
            inserted, duplicate_txhash = _flush(connection, batch, inserted, duplicate_txhash)
        connection.commit()
    finally:
        connection.close()
    if database_path.exists():
        database_path.unlink()
    temporary.replace(database_path)
    manifest = {
        "status": "complete",
        "dataset_name": DATASET_NAME,
        "label": DATASET_LABEL,
        "source_note": SOURCE_NOTE,
        "engine": "Microsoft SQL Server",
        "database_name_in_script": "Bitcoin",
        "table": "dbo.mempool",
        "source_file": str(source),
        "source_bytes": source_stat.st_size,
        "imported_transactions": inserted,
        "duplicate_txhash": duplicate_txhash,
        "skipped_rows": skipped_rows,
        "fee_rejected": fee_rejected,
        "fee_checked_against_descendant": fee_checked_against_descendant,
        "fee_descendant_agreed": fee_descendant_agreed,
        "fee_descendant_disagreed": fee_descendant_disagreed,
        "de_txid_disagreements": txid_disagreements,
        "entry_time_min_unix": time_min,
        "entry_time_max_unix": time_max,
        "entry_time_min": None if time_min is None else _iso(time_min),
        "entry_time_max": None if time_max is None else _iso(time_max),
        "limit": limit,
        "snapshot_reconstruction": (
            "The script is one table of INSERT rows and has no second observation key. "
            "Published text describes collection from 19 April 2021 through 23 April 2021, "
            "and the file has no removal time. The loaded rows are the collected transaction pool. "
            "They are not a reconstructed mempool at one instant."
        ),
        "imported_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _prepared_cache_path(database_path: Path) -> Path:
    return database_path.with_name(database_path.stem + ".prepared.pkl")


def _read_prepared_frame(database_path: Path) -> Optional[dict[str, Any]]:
    path = _prepared_cache_path(database_path)
    if not path.is_file():
        return None
    stat = database_path.stat()
    try:
        with path.open("rb") as handle:
            payload = pickle.load(handle)
    except (OSError, pickle.UnpicklingError, EOFError):
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("bytes") != stat.st_size or payload.get("mtime_ns") != stat.st_mtime_ns:
        return None
    frame = payload.get("frame")
    if not isinstance(frame, pd.DataFrame):
        return None
    return payload


def _write_prepared_frame(database_path: Path, frame: pd.DataFrame, counters: dict[str, int]) -> None:
    path = _prepared_cache_path(database_path)
    stat = database_path.stat()
    temporary = path.with_suffix(".pkl.tmp")
    payload = {
        "bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "row_count": int(len(frame)),
        "counters": counters,
        "frame": frame,
    }
    with temporary.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)


def _load_summary(
    manifest: dict[str, Any],
    *,
    records_count: int,
    database_rows: int,
    limit: Optional[int],
    unavailable: int,
    confirmed_external: int,
    unresolved: int,
) -> dict[str, Any]:
    summary = dict(manifest)
    summary.update({
        "loaded_transactions": records_count,
        "database_row_count": database_rows,
        "manifest_imported_transactions": manifest.get("imported_transactions"),
        "imported_transactions": database_rows,
        "dataset_name": DATASET_DISPLAY_NAME,
        "authors": DATASET_AUTHORS,
        "source_url": DATASET_SOURCE_URL,
        "source_file": DATASET_SOURCE_FILE,
        "full_dataset": limit is None and records_count == database_rows,
        "load_limit": limit,
        "scope": "explicit_entry_time_subset" if limit is not None else "full_historical_dataset_pool",
        "selection_method": (
            "Earliest entry time using SQL LIMIT. This is an explicit subset, not the full imported pool."
            if limit is not None
            else "All imported rows. No row limit was applied."
        ),
        "unavailable_input_lists": unavailable,
        "confirmed_external_parent_refs": confirmed_external,
        "unresolved_parent_refs": unresolved,
        "label": DATASET_LABEL if limit is not None else FULL_POOL_LABEL,
    })
    return summary


def load_snapshot_frame(
    directory: Optional[Path] = None,
    *,
    limit: Optional[int] = None,
    imported_limit: Optional[int] = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    database_path, manifest_path = cache_paths(directory, imported_limit)
    manifest = _read_manifest(manifest_path)
    if not database_path.is_file() or not manifest or manifest.get("status") != "complete":
        raise DatasetNotImported(
            "The dataset cache is not imported. Run python -u scripts/import_mempool_dataset.py"
        )
    if limit is None and imported_limit is None:
        cached = _read_prepared_frame(database_path)
        if cached is not None:
            frame = cached["frame"]
            database_rows = count_imported_rows(directory)
            counters = cached.get("counters") or {}
            if int(len(frame)) == database_rows == int(cached.get("row_count") or -1):
                return frame, _load_summary(
                    manifest,
                    records_count=int(len(frame)),
                    database_rows=database_rows,
                    limit=None,
                    unavailable=int(counters.get("unavailable") or 0),
                    confirmed_external=int(counters.get("confirmed_external") or 0),
                    unresolved=int(counters.get("unresolved") or 0),
                )
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    try:
        if limit is None:
            query = "SELECT * FROM transactions ORDER BY time_unix, txhash"
            rows = list(connection.execute(query))
        else:
            query = "SELECT * FROM transactions ORDER BY time_unix, txhash LIMIT ?"
            rows = list(connection.execute(query, (int(limit),)))
    finally:
        connection.close()
    if limit is not None:
        rows = rows[: int(limit)]
    present = {str(row["txhash"]) for row in rows}
    records = []
    unresolved = 0
    confirmed_external = 0
    unavailable = 0
    for row in rows:
        refs, ref_note = input_refs_for_row(row["vin_json"], row["depends_json"], present)
        if refs is None:
            unavailable += 1
        else:
            for ref in refs:
                if ref.get("kind") != "parent":
                    continue
                if ref.get("confirmed") is True:
                    confirmed_external += 1
                elif ref.get("txid") not in present:
                    unresolved += 1
        fee = row["fee_satoshis"]
        vsize = row["vsize"]
        reliable_size = isinstance(vsize, int) and vsize > 0
        serialized = row["serialized_size"]
        found_at = None if row["time_unix"] is None else _iso(int(row["time_unix"]))
        records.append({
            "txid": row["txhash"],
            "fee": None if fee is None else int(fee),
            "fee_rate": None if fee is None or not reliable_size else int(fee) / int(vsize),
            "fee_rate_basis": "sat_per_vb",
            "size": None if serialized is None or int(serialized) <= 0 else int(serialized),
            "vsize": vsize,
            "vsize_vb": float(vsize) if reliable_size else None,
            "vsize_reliable": reliable_size,
            "weight": row["weight"],
            "weight_from_api": row["weight"] is not None,
            "found_at": found_at,
            "input_refs": refs,
            "input_ref_note": ref_note,
            "data_source": "historical_dataset",
        })
    database_rows = count_imported_rows(directory)
    frame = pd.DataFrame.from_records(records)
    if limit is None and imported_limit is None and len(frame) == database_rows:
        _write_prepared_frame(
            database_path,
            frame,
            {
                "unavailable": unavailable,
                "confirmed_external": confirmed_external,
                "unresolved": unresolved,
            },
        )
    return frame, _load_summary(
        manifest,
        records_count=len(records),
        database_rows=database_rows,
        limit=limit,
        unavailable=unavailable,
        confirmed_external=confirmed_external,
        unresolved=unresolved,
    )


def _iter_value_rows(source: Path, *, limit: Optional[int]) -> Iterator[list[Any]]:
    produced = 0
    with open_sql(source) as handle:
        for line in handle:
            if "VALUES (" not in line:
                continue
            values = parse_insert_values(line)
            if values is None:
                continue
            yield values
            produced += 1
            if limit is not None and produced >= limit:
                return


def _flush(connection: sqlite3.Connection, batch: list[tuple], inserted: int, duplicates: int) -> tuple[int, int]:
    before = connection.total_changes
    connection.executemany(
        """
        INSERT OR IGNORE INTO transactions (
            txhash, fee_satoshis, fee_note, vsize, weight, serialized_size, time_unix, height,
            descendantcount, descendantfees, ancestorcount, ancestorfees, depends_json, vin_json,
            wtxid, de_txid, bip125, row_order
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        batch,
    )
    added = connection.total_changes - before
    return inserted + added, duplicates + (len(batch) - added)


def _read_manifest(path: Path) -> Optional[dict[str, Any]]:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _iso(unix_seconds: int) -> str:
    return datetime.fromtimestamp(int(unix_seconds), timezone.utc).isoformat()
