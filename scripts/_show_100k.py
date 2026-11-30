import json
from pathlib import Path

rows = [
    json.loads(line)
    for line in Path("experiment_outputs/scalability_primary/rows.jsonl").read_text(encoding="utf-8").splitlines()
    if line.strip()
]
for row in rows:
    if row.get("n") != 100000:
        continue
    print(
        row["plan"],
        row["seed"],
        "gen", row.get("generate_seconds"),
        "graph", row.get("graph_cold_seconds"),
        "fee_sel", row.get("fee_selection_seconds"),
        "fee_cold", row.get("fee_cold_seconds"),
        "ml_cached", row.get("ml_cached_seconds"),
        "fee", int(row["fee_satoshis"]),
        "ml", int(row["ml_fee_satoshis"]),
        "peak", row["peak_traced_bytes"],
        "val", row.get("fee_validation"), row.get("ml_validation"),
    )
