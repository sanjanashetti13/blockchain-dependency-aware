"""Compare Task 19 and Task 20 construction in one process.

Production modules stay as they are. Task 19 is a generated copy with the three
Task 20 edits reversed. Tracing stays off. One warm-up per version and snapshot
is discarded, then five measured calls alternate order.
"""

from __future__ import annotations

import ctypes
import gc
import hashlib
import importlib.util
import json
import platform
import shutil
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "experiment_outputs" / "runtime_regression"
SOURCE_DIR = OUTPUT / "_sources"
REFERENCE_PATH = ROOT / "experiment_outputs" / "ancestor_graph_selection" / "reference_selections.json"
TASK19_SUMMARY = ROOT / "experiment_outputs" / "single_pass_ancestor" / "summary.json"
TASK20_SUMMARY = ROOT / "experiment_outputs" / "overlapping_ancestor" / "summary.json"
REPETITIONS = 5
MODULES = ("snapshot_contract.py", "dependency_graph.py", "dependency_selector.py")

SNAPSHOT_OLD = '''            parent_id = role_info.get("txid")
            vout_value = ref.get("vout") if isinstance(ref, dict) else None
            parsed = None
            if isinstance(ref, dict) and ref.get("kind") == "parent" and ref.get("txid") and vout_index is not None:
                parsed = vout_index(vout_value)
            fast_parent = parsed is not None and not isinstance(vout_value, bool)
            problem = None
            if structural_problem is not None and not fast_parent:
                problem = structural_problem(ref)
            if problem:
                structural = True
                issues.append(problem)
            if role_name == "unresolved":
                unresolved_references += 1
                structural = True
            vout = parsed
'''

SNAPSHOT_TASK19 = '''            parent_id = role_info.get("txid")
            vout_value = ref.get("vout") if isinstance(ref, dict) else None
            fast_parent = False
            if isinstance(ref, dict) and ref.get("kind") == "parent" and ref.get("txid") and vout_index is not None:
                parsed = vout_index(vout_value)
                fast_parent = parsed is not None and vout_value is not None and not isinstance(vout_value, bool)
            problem = None
            if structural_problem is not None and not fast_parent:
                problem = structural_problem(ref)
            if problem:
                structural = True
                issues.append(problem)
            if role_name == "unresolved":
                unresolved_references += 1
                structural = True
            vout = None
            if isinstance(ref, dict) and vout_index is not None:
                vout = vout_index(vout_value)
'''

GRAPH_OLD = '''        direct = row.get("direct") or []
        if len(direct) > 1:
            parents_of[txid] = sorted(set(direct))
        elif direct:
            parents_of[txid] = direct
        edge_rows.extend(row.get("edges") or [])
        outpoints_by_txid[txid] = row.get("outpoints") or []
'''

GRAPH_TASK19 = '''        direct = list(row.get("direct") or [])
        if len(direct) > 1:
            parents_of[txid] = sorted(set(direct))
        elif direct:
            parents_of[txid] = direct
        edge_rows.extend(row.get("edges") or [])
        outpoints_by_txid[txid] = list(row.get("outpoints") or [])
'''


def _replace_once(text: str, old: str, new: str, label: str) -> str:
    found = text.count(old)
    if found != 1:
        raise SystemExit(f"{label} matched {found} times")
    return text.replace(old, new, 1)


def _task19_selector(text: str) -> str:
    start = text.find("def _all_totals_exact(")
    end = text.find("def _explicit_closure_sums(")
    if start < 0 or end < 0 or start > end:
        raise SystemExit("Task 20 exact-check function was not found")
    exact = '''def _exact_total(value: float) -> bool:
    """Integer-valued floats within the exact mantissa add in any order."""
    if value != value or value in {float("inf"), float("-inf")}:
        return False
    if abs(value) >= 2**53:
        return False
    return float(int(value)) == value


'''
    text = text[:start] + exact + text[end:]
    aggregate_start = text.find("def _aggregate_ancestor_totals(")
    aggregate_end = text.find("def _assign_explicit(")
    if aggregate_start < 0 or aggregate_end < 0:
        raise SystemExit("aggregator function was not found")
    aggregate = '''def _aggregate_ancestor_totals(
    eligible: dict[str, dict[str, Any]],
    parents_of: dict[str, list[str]],
    children_of: dict[str, list[str]],
    fee_left: dict[str, float],
    size_left: dict[str, float],
    count_left: dict[str, int],
    detail: dict[str, Any],
) -> int:
    """Sum each ancestor package once along a single parent.

    A child total is its own fee and size plus its parent's package total.
    Shared ancestors make that identity false, so those nodes add the sorted
    closure explicitly. The explicit sum is the same order as the previous walk.
    """
    if any(not _exact_total(item["fee"]) or not _exact_total(item["size"]) for item in eligible.values()):
        detail["aggregation"] = "explicit-closure"
        detail["aggregation_fallback_reason"] = "a fee or size is not an exact integer"
        detail["aggregation_fallbacks"] = len(eligible)
        return _explicit_closure_sums(eligible, fee_left, size_left, count_left, {}, {})
    indegree = {txid: len(parents_of[txid]) for txid in eligible}
    ready = [txid for txid, degree in indegree.items() if degree == 0]
    order: list[str] = []
    while ready:
        txid = ready.pop()
        order.append(txid)
        for child in children_of.get(txid, ()):
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
    done: set[str] = set()
    visits = 0
    fallbacks = 0
    for txid in order:
        item = eligible[txid]
        parents = parents_of[txid]
        if not parents:
            fee_left[txid] = item["fee"]
            size_left[txid] = item["size"]
            count_left[txid] = 1
            done.add(txid)
            continue
        if len(parents) == 1 and len(item["ancestors"]) == count_left[parents[0]]:
            parent = parents[0]
            fee_left[txid] = item["fee"] + fee_left[parent]
            size_left[txid] = item["size"] + size_left[parent]
            count_left[txid] = 1 + count_left[parent]
            done.add(txid)
            continue
        fallbacks += 1
        visits += _assign_explicit(txid, item, eligible, fee_left, size_left, count_left)
        done.add(txid)
    for txid, item in eligible.items():
        if txid in done:
            continue
        fallbacks += 1
        visits += _assign_explicit(txid, item, eligible, fee_left, size_left, count_left)
    detail["aggregation_fallbacks"] = fallbacks
    if fallbacks:
        detail["aggregation_fallback_reason"] = "overlapping parents, a cycle, or an ancestor set the single-parent total does not describe"
    return visits


'''
    return text[:aggregate_start] + aggregate + text[aggregate_end:]


def _write_sources() -> dict[str, str]:
    if SOURCE_DIR.exists():
        shutil.rmtree(SOURCE_DIR)
    hashes = {}
    for version in ("task19", "task20"):
        directory = SOURCE_DIR / version
        directory.mkdir(parents=True)
        for name in MODULES:
            source = (ROOT / name).read_text(encoding="utf-8")
            if version == "task19":
                if name == "snapshot_contract.py":
                    source = _replace_once(source, SNAPSHOT_OLD, SNAPSHOT_TASK19, name)
                elif name == "dependency_graph.py":
                    source = _replace_once(source, GRAPH_OLD, GRAPH_TASK19, name)
                elif name == "dependency_selector.py":
                    source = _task19_selector(source)
            path = directory / name
            path.write_text(source, encoding="utf-8")
            hashes[f"{version}/{name}"] = hashlib.sha256(source.encode()).hexdigest()
    return hashes


def _load_version(version: str) -> Any:
    directory = SOURCE_DIR / version
    saved = {name[:-3]: sys.modules.get(name[:-3]) for name in MODULES}

    def load(module_name: str, filename: str) -> Any:
        spec = importlib.util.spec_from_file_location(module_name, directory / filename)
        if spec is None or spec.loader is None:
            raise SystemExit(f"could not load {filename}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return module

    load("snapshot_contract", "snapshot_contract.py")
    graph = load("dependency_graph", "dependency_graph.py")
    selector = load("dependency_selector", "dependency_selector.py")
    for name, module in saved.items():
        if module is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = module
    selector._paired_graph = graph
    return selector


def _memory() -> dict[str, int]:
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return {
        "memory_load_percent": int(status.dwMemoryLoad),
        "available_physical_bytes": int(status.ullAvailPhys),
        "total_physical_bytes": int(status.ullTotalPhys),
    }


def _cpu_ticks() -> tuple[int, int, int]:
    class FILETIME(ctypes.Structure):
        _fields_ = [("low", ctypes.c_uint), ("high", ctypes.c_uint)]

    idle, kernel, user = FILETIME(), FILETIME(), FILETIME()
    ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))

    def ticks(value: FILETIME) -> int:
        return (value.high << 32) + value.low

    return ticks(idle), ticks(kernel), ticks(user)


def _cpu_sample(seconds: float = 0.2) -> dict[str, float]:
    idle0, kernel0, user0 = _cpu_ticks()
    time.sleep(seconds)
    idle1, kernel1, user1 = _cpu_ticks()
    idle = idle1 - idle0
    total = (kernel1 - kernel0) + (user1 - user0)
    busy = max(total - idle, 0)
    return {"sample_seconds": seconds, "busy_fraction": (busy / total) if total else 0.0}


def _spread(values: list[float]) -> dict[str, float | int]:
    ordered = sorted(values)
    return {
        "median": ordered[len(ordered) // 2],
        "min": ordered[0],
        "max": ordered[-1],
        "count": len(ordered),
    }


def _txid_sha256(txids: list[str]) -> str:
    return hashlib.sha256("\n".join(txids).encode()).hexdigest()


def _once(selector: Any, frame: Any, capacity: dict[str, Any]) -> dict[str, Any]:
    if tracemalloc.is_tracing():
        raise SystemExit("tracemalloc is already tracing")
    from strategy_comparison import valid_revenue

    result = selector.select_dependency_fee_rate(frame, capacity, trace_memory=False)
    runtime = result["runtime"]
    detail = runtime["selection_detail"]
    validation = result["validation"]
    sections = getattr(selector._paired_graph.build_dependency_graph, "last_sections", {}) or {}
    txids = list(result["txids"])
    return {
        "valid_fee": valid_revenue(validation),
        "validity": validation.get("status"),
        "selected_count": len(txids),
        "selected_size": validation.get("total_size"),
        "txid_sha256": _txid_sha256(txids),
        "total_seconds": runtime["total_seconds"],
        "graph_seconds": runtime["graph_seconds"],
        "eligibility_seconds": runtime["eligibility_seconds"],
        "selection_seconds": runtime["selection_seconds"],
        "validation_seconds": runtime["validation_seconds"],
        "init_seconds": detail.get("init_seconds"),
        "dependency_report_seconds": sections.get("dependency_report_seconds"),
        "link_seconds": sections.get("link_seconds"),
        "closure_member_visits": detail.get("closure_member_visits"),
        "aggregation_fallbacks": detail.get("aggregation_fallbacks"),
        "gc_counts_before": None,
    }


def _measure(selector: Any, frame: Any, capacity: dict[str, Any], other_selector: Any, other_frame: Any) -> dict[str, Any]:
    versions = (("task19", selector, frame), ("task20", other_selector, other_frame))
    for _name, impl, impl_frame in versions:
        _once(impl, impl_frame, capacity)
    runs: dict[str, list[dict[str, Any]]] = {"task19": [], "task20": []}
    for repetition in range(REPETITIONS):
        order = versions if repetition % 2 == 0 else tuple(reversed(versions))
        for name, impl, impl_frame in order:
            before = gc.get_count()
            sample = _once(impl, impl_frame, capacity)
            sample["gc_counts_before"] = list(before)
            sample["repetition"] = repetition
            sample["order_index"] = 0 if order[0][0] == name else 1
            runs[name].append(sample)
            print(
                name,
                repetition,
                "total",
                round(sample["total_seconds"], 3),
                "graph",
                round(sample["graph_seconds"], 3),
                "sel",
                round(sample["selection_seconds"], 3),
                "val",
                round(sample["validation_seconds"], 3),
                "fee",
                sample["valid_fee"],
                "hash",
                sample["txid_sha256"][:12],
                flush=True,
            )
    return runs


def _historical(path: Path, instance_id: str) -> dict[str, Any] | None:
    if not path.exists():
        return None
    document = json.loads(path.read_text(encoding="utf-8"))
    for record in document["measurements"]["records"]:
        if record["instance_id"] == instance_id:
            ancestor = record["ancestor"]
            return {
                "source": str(path.relative_to(ROOT)).replace("\\", "/"),
                "total_seconds": ancestor["total_seconds"],
                "graph_seconds": ancestor["graph_seconds"],
                "eligibility_seconds": ancestor["eligibility_seconds"],
                "selection_seconds": ancestor["selection_seconds"],
                "validation_seconds": ancestor["validation_seconds"],
                "init_seconds": ancestor.get("init_seconds"),
                "txid_sha256": ancestor.get("txid_sha256"),
                "valid_fee": ancestor.get("valid_fee"),
            }
    return None


def _stage_summary(runs: list[dict[str, Any]]) -> dict[str, Any]:
    keys = (
        "total_seconds",
        "graph_seconds",
        "eligibility_seconds",
        "selection_seconds",
        "validation_seconds",
        "init_seconds",
        "dependency_report_seconds",
        "link_seconds",
    )
    summary = {key: _spread([float(run[key]) for run in runs]) for key in keys}
    summary["txid_sha256"] = sorted({run["txid_sha256"] for run in runs})
    summary["valid_fee"] = sorted({run["valid_fee"] for run in runs})
    summary["selected_size"] = sorted({run["selected_size"] for run in runs})
    summary["validity"] = sorted({run["validity"] for run in runs})
    summary["closure_member_visits"] = sorted({run["closure_member_visits"] for run in runs})
    summary["runs"] = runs
    return summary


def _agree(left: dict[str, Any], right: dict[str, Any], expected: dict[str, Any] | None) -> dict[str, Any]:
    same = {
        "txid_sha256": left["txid_sha256"] == right["txid_sha256"],
        "selected_size": left["selected_size"] == right["selected_size"],
        "valid_fee": left["valid_fee"] == right["valid_fee"],
        "validity": left["validity"] == right["validity"] == "pass",
    }
    if expected is not None:
        same["reference_txid"] = left["txid_sha256"] == expected["txid_sha256"] and right["txid_sha256"] == expected["txid_sha256"]
        same["reference_fee"] = left["valid_fee"] == expected["fee"] and right["valid_fee"] == expected["fee"]
        same["reference_size"] = left["selected_size"] == expected["size"] and right["selected_size"] == expected["size"]
    same["agree"] = all(same.values())
    return same


def _python_loop() -> float:
    started = time.perf_counter()
    total = 0
    for value in range(8_000_000):
        total += value
    elapsed = time.perf_counter() - started
    if total != 31999996000000:
        raise SystemExit("python loop checksum changed")
    return elapsed


def _git_text(args: list[str]) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return (completed.stdout + completed.stderr).strip()


def main() -> None:
    sys.path.insert(0, str(ROOT))
    import numpy
    import pandas as pd

    from experiments.ml_local_search.run import training_instances
    from sipa_mempool import load_first_snapshot
    from strategy_comparison import _capacity, _fingerprint

    if not TASK19_SUMMARY.exists() or not TASK20_SUMMARY.exists():
        raise SystemExit("Task 19 or Task 20 summary.json is missing")
    source_hashes = _write_sources()
    task19 = _load_version("task19")
    task20 = _load_version("task20")
    import dependency_selector as production
    if not hasattr(production, "_all_totals_exact") or hasattr(task19, "_all_totals_exact"):
        raise SystemExit("version loading changed the production selector")
    if not hasattr(task19, "_exact_total") or hasattr(task20, "_exact_total"):
        raise SystemExit("Task 19 copy did not restore the previous integer check")

    only = set(sys.argv[1:])
    reference = {row["instance_id"]: row for row in json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))}
    cases = []
    for item in training_instances():
        if item["split"] != "test":
            continue
        cases.append({
            "instance_id": item["instance_id"],
            "role": "held_out_synthetic",
            "frame": item["frame"],
            "capacity": _capacity(item["capacity"]),
            "fingerprint": item["fingerprint"],
        })
    for path in sorted((ROOT / "data" / "sipa_mempool").glob("*.dat.xz")):
        rows, report = load_first_snapshot(path)
        frame = pd.DataFrame(rows)
        cases.append({
            "instance_id": path.name,
            "role": "historical_sipa_snapshot",
            "frame": frame,
            "capacity": _capacity(1_000_000),
            "fingerprint": _fingerprint(frame),
            "snapshot_time_utc": report.get("snapshot_time_utc"),
            "source_sha256": report.get("sha256"),
        })
    if only:
        cases = [case for case in cases if case["instance_id"] in only]
        missing = only.difference(case["instance_id"] for case in cases)
        if missing:
            raise SystemExit(f"unknown instance ids: {sorted(missing)}")

    environment = {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "numpy": numpy.__version__,
        "pandas": pd.__version__,
        "tracemalloc": tracemalloc.is_tracing(),
        "memory_before": _memory(),
        "cpu_before": _cpu_sample(),
        "python_loop_seconds_before": _python_loop(),
        "git_status_short": _git_text(["status", "--short", "--", *MODULES, "experiments/single_pass_ancestor/run.py", "experiments/overlapping_ancestor/run.py"]),
        "git_diff_stat": _git_text(["diff", "--stat", "--", *MODULES]),
        "source_sha256": source_hashes,
    }
    print("loop", round(environment["python_loop_seconds_before"], 3), "cpu", round(environment["cpu_before"]["busy_fraction"], 3), flush=True)

    records = []
    discrepancy = None
    for case in cases:
        print("CASE", case["instance_id"], flush=True)
        frame19 = case["frame"].copy(deep=True)
        frame20 = case["frame"].copy(deep=True)
        measured = _measure(task19, frame19, case["capacity"], task20, frame20)
        first19 = measured["task19"][0]
        first20 = measured["task20"][0]
        agreement = _agree(first19, first20, reference.get(case["instance_id"]))
        for run in measured["task19"] + measured["task20"]:
            if (
                run["txid_sha256"] != first19["txid_sha256"]
                or run["valid_fee"] != first19["valid_fee"]
                or run["selected_size"] != first19["selected_size"]
                or run["validity"] != "pass"
            ):
                agreement["stable_across_repetitions"] = False
                break
        else:
            agreement["stable_across_repetitions"] = True
        record = {
            "instance_id": case["instance_id"],
            "role": case["role"],
            "fingerprint": case["fingerprint"],
            "snapshot_time_utc": case.get("snapshot_time_utc"),
            "source_sha256": case.get("source_sha256"),
            "agreement": agreement,
            "task19": _stage_summary(measured["task19"]),
            "task20": _stage_summary(measured["task20"]),
            "historical_task19": _historical(TASK19_SUMMARY, case["instance_id"]),
            "historical_task20": _historical(TASK20_SUMMARY, case["instance_id"]),
        }
        records.append(record)
        if not agreement["agree"] or not agreement["stable_across_repetitions"]:
            discrepancy = case["instance_id"]
            break

    environment["memory_after"] = _memory()
    environment["cpu_after"] = _cpu_sample()
    environment["python_loop_seconds_after"] = _python_loop()
    document = {
        "reproduction": "python -m experiments.runtime_regression.run",
        "methodology": {
            "clock": "time.perf_counter inside select_dependency_fee_rate",
            "process": "both versions are loaded in this process from generated copies",
            "inputs": "each version receives its own deep copy of the frame",
            "warmup": "one discarded call per version per case; task19 is warmed before task20",
            "repetitions": REPETITIONS,
            "order": "even repetitions run task19 then task20; odd repetitions reverse that order",
            "trace_memory": False,
            "local_search": "not included",
            "production_modules": "restored after the copies load and not edited",
        },
        "environment": environment,
        "discrepancy": discrepancy,
        "records": records,
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    output_name = "summary.json" if not only else "summary_" + "_".join(sorted(only)) + ".json"
    (OUTPUT / output_name).write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print("WROTE", OUTPUT / output_name, "discrepancy", discrepancy, flush=True)
    if discrepancy:
        raise SystemExit(f"implementations disagree on {discrepancy}")


if __name__ == "__main__":
    main()
