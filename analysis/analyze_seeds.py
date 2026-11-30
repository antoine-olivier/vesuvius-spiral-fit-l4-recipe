"""Step 8: FP64 against FP32 with normals over 3 seeds (1 = chain-L4, 2 and 3 = seeds-L4).

Usage (from the repository root): python analysis/analyze_seeds.py [logs folder]
Default logs folder: <repository root>/logs
Reads summary.json (last_metric.metrics) and run.log (satisfied_unattached_pcls / _points, steady throughput 2000->10000).
Writes analysis/output/tableau-seeds.md (the table below) and prints it.
"""
import json
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
lab = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "logs"
sources = {
    (1, 64): lab / "chain-L4" / "runs" / "full_fp64_norm",
    (1, 32): lab / "chain-L4" / "runs" / "full_fp32_norm",
}
for seed in (2, 3):
    for fp in (64, 32):
        sources[(seed, fp)] = lab / "seeds-L4" / "runs" / f"s{seed}_fp{fp}_norm"


def frac(m):
    return (int(m.group(1)) / int(m.group(2)) * 100) if m else None


def read(d):
    if not (d / "summary.json").exists():
        return None
    s = json.loads((d / "summary.json").read_text())
    log = (d / "run.log").read_text(errors="replace")
    pcl = re.search(r"satisfied_unattached_pcls = (\d+)/(\d+)", log)
    pts = re.search(r"satisfied_unattached_pcl_points = (\d+)/(\d+)", log)
    pr = re.findall(r"PROGRESS Optimizing — ([\d,]+)/[\d,]+ iterations .*?elapsed (?:(\d+)m )?(\d+)s", log)
    pts_t = [(int(a.replace(",", "")), (int(b) * 60 if b else 0) + int(c)) for a, b, c in pr]
    its = None
    if len(pts_t) >= 2:
        p1 = next((p for p in pts_t if p[0] >= 2000), pts_t[0])
        p2 = pts_t[-1]
        if p2[1] > p1[1] and p2[0] > p1[0]:
            its = (p2[0] - p1[0]) / (p2[1] - p1[1])
    lm = (s.get("last_metric") or {}).get("metrics", {})
    return {
        "rc": s["fit_code"], "reason": s["stop_reason"], "wall": s["fit_duration_s"],
        "pcl": frac(pcl), "pts": frac(pts), "loss": lm.get("total_loss"),
        "umb": lm.get("umbilicus_loss"), "dn": lm.get("dense_normals_loss"),
        "nonfin": lm.get("nonfinite_grad_steps"), "its": its,
    }


rows, data = [], {}
for (seed, fp), d in sorted(sources.items()):
    r = read(d)
    data[(seed, fp)] = r
    if r is None:
        rows.append(f"| {seed} | FP{fp} | missing | | | | | | |")
    else:
        rows.append(
            f"| {seed} | FP{fp} | rc={r['rc']} ({r['reason']}) | {r['wall']} s | {r['its']:.2f} | "
            f"{r['loss']:.2f} | {r['umb']:.4f} | {r['pcl']:.2f} % | {r['pts']:.2f} % |"
            if r["its"] and r["loss"] is not None and r["pcl"] is not None
            else f"| {seed} | FP{fp} | rc={r['rc']} ({r['reason']}) | {r['wall']} s | incomplete | | | | |"
        )

out = ["# Step 8: FP64 against FP32 with normals, seeds 1, 2, 3 (L4, 10,001 steps, z=[7000,7200))", "",
       "| Seed | Precision | End | Duration | steady it/s | Total loss | umbilicus_loss | PCLs satisfied | Points satisfied |",
       "| --- | --- | --- | --- | --- | --- | --- | --- | --- |", *rows, ""]

def col(fp, key):
    return [data[(s, fp)][key] for s in (1, 2, 3)
            if data.get((s, fp)) and data[(s, fp)]["rc"] == 0 and data[(s, fp)][key] is not None]

out += ["| Quantity | FP64 (mean ± standard deviation, n) | FP32 (mean ± standard deviation, n) | Paired FP32 − FP64 difference per seed |",
        "| --- | --- | --- | --- |"]
for key, label, fmt in (("pcl", "PCLs satisfied (%)", "{:.2f}"), ("pts", "Points satisfied (%)", "{:.2f}"),
                        ("loss", "Total loss", "{:.2f}"), ("umb", "umbilicus_loss", "{:.4f}"),
                        ("its", "Steady throughput (it/s)", "{:.2f}")):
    cells = []
    for fp in (64, 32):
        v = col(fp, key)
        cells.append(f"{fmt.format(st.mean(v))} ± {fmt.format(st.stdev(v)) if len(v) > 1 else 'n/a'} (n={len(v)})" if v else "n/a")
    diffs = []
    for s in (1, 2, 3):
        a, b = data.get((s, 64)), data.get((s, 32))
        if a and b and a["rc"] == 0 and b["rc"] == 0 and a[key] is not None and b[key] is not None:
            diffs.append(b[key] - a[key])
    dtxt = ", ".join(fmt.format(x) for x in diffs) if diffs else "n/a"
    out.append(f"| {label} | {cells[0]} | {cells[1]} | {dtxt} |")
out.append("")
text = "\n".join(out)
out_dir = ROOT / "analysis" / "output"
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "tableau-seeds.md").write_text(text, encoding="utf-8")
print(text)
