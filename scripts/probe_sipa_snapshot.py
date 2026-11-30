"""Download two small daily dumps and print the first snapshot of each. No selectors."""
from __future__ import annotations

import hashlib
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sipa_mempool import load_first_snapshot

FILES = [
    "https://bitcoin.sipa.be/mempool_dumps/recent/20251011_60s.dat.xz",
    "https://bitcoin.sipa.be/mempool_dumps/recent/20260215_60s.dat.xz",
]
DEST = ROOT / "data" / "sipa_mempool"


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    for url in FILES:
        name = url.rsplit("/", 1)[-1]
        path = DEST / name
        if not path.exists():
            print("downloading", url, flush=True)
            urllib.request.urlretrieve(url, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        print("file", name, "bytes", path.stat().st_size, "sha256", digest, flush=True)
        rows, report = load_first_snapshot(path)
        report["downloaded_at_utc"] = datetime.now(timezone.utc).isoformat()
        report["source_url"] = url
        print(report, flush=True)
        print("rows", len(rows), flush=True)


if __name__ == "__main__":
    main()
