"""Results 1 and 2: stage timings of the recipe (L4 and T4), import reports, and the outcome of the blocked fits.

Usage (from the repository root): python analysis/recipe_timings.py

Result 1: setup before optimisation = deps + villa_sync + build_store_tools + rclone_inputs + import + verify_window
(+ rclone_normals on the L4, which is downloaded before the with-normals fits and is counted in the text's L4 figure).
Result 2: the import reports (report.json) give the end-to-end import time; the stopped fits give the hang evidence.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"


def stages(machine):
    rows = []
    for r in csv.reader((LOGS / machine / "timings.csv").read_text().splitlines()):
        if r:
            rows.append((r[0], int(r[1])))
    return rows


print("== Result 1: setup before optimisation ==")
for machine, setup in (("chain-L4", ["deps", "villa_sync", "build_store_tools", "rclone_inputs", "import_100k_s1", "verify_window"]),
                       ("chain-T4", ["deps", "villa_sync", "build_store_tools", "rclone_inputs", "import_100k", "verify_window"])):
    rows = stages(machine)
    first = {}
    for name, s in rows:
        first.setdefault(name, s)  # first occurrence (the window check is repeated later in the L4 chain)
    parts = {n: first[n] for n in setup}
    tot = sum(parts.values())
    print(f"{machine}: " + ", ".join(f"{n}={s}" for n, s in parts.items()))
    print(f"  sum of setup stages = {tot} s ({tot / 60:.1f} min)")
    if "rclone_normals" in first:
        print(f"  + rclone_normals = {first['rclone_normals']} s -> {tot + first['rclone_normals']} s "
              f"({(tot + first['rclone_normals']) / 60:.1f} min)")
    if machine == "chain-T4":
        print(f"  + import_100k_s1 (single-shard re-import) = {first['import_100k_s1']} s -> {tot + first['import_100k_s1']} s")

print()
print("== Result 2: import reports ==")
for label, path in (("L4 single shard", "chain-L4/store-100k/report.json"),
                    ("T4 sharded store", "chain-T4/store-100k/report.json"),
                    ("T4 single shard", "chain-T4/store-100k-s1/report.json")):
    rep = json.loads((LOGS / path).read_text())
    n_shard = len(rep.get("per_shard", []))
    print(f"{label}: fibers={rep['fibers']} shards key={rep.get('shards', 'absent')} per_shard entries={n_shard} "
          f"end_to_end_seconds={rep['end_to_end_seconds']:.1f} native_import_seconds={rep['native_import_seconds']:.1f}")

print()
print("== Result 2: fits stopped on the sharded store (T4) ==")
for run in ("cal200", "cal200_5k", "cal200_s1"):
    s = json.loads((LOGS / "chain-T4" / "runs" / run / "summary.json").read_text())
    print(f"{run}: fit_code={s['fit_code']} stop_reason={s['stop_reason']} fit_duration_s={s['fit_duration_s']} "
          f"metrics_lines={s['metrics_lines']} sec_per_step_wall={s['sec_per_step_wall']}")
