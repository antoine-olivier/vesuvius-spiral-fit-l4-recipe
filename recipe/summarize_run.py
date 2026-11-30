import json, os, hashlib, sys
from pathlib import Path

run_dir = Path(sys.argv[1])
fit_code = int(sys.argv[2])
stop_reason = sys.argv[3]
fit_dt = int(sys.argv[4])

metrics_path = run_dir / "metrics.jsonl"
n_steps = 0
first_m = last_m = None
if metrics_path.exists():
    lines = [l.strip() for l in metrics_path.read_text().splitlines() if l.strip()]
    n_steps = len(lines)
    if lines:
        first_m = json.loads(lines[0])
        last_m = json.loads(lines[-1])

vram_peak = None
vram_path = run_dir / "vram.csv"
if vram_path.exists():
    vals = []
    for l in vram_path.read_text().splitlines():
        parts = [p.strip() for p in l.split(",")]
        if len(parts) >= 2:
            try:
                vals.append(float(parts[1]))
            except ValueError:
                pass
    if vals:
        vram_peak = max(vals)

files_sha = {}
for p in sorted(run_dir.glob("*")):
    if p.is_file() and p.stat().st_size < 200_000_000:
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        files_sha[p.name] = {"bytes": p.stat().st_size, "sha256": h.hexdigest()}

summary = {
    "fit_code": fit_code,
    "stop_reason": stop_reason,
    "fit_duration_s": fit_dt,
    "metrics_lines": n_steps,
    "sec_per_step_wall": round(fit_dt / n_steps, 4) if n_steps > 0 else None,
    "vram_peak_mib": vram_peak,
    "first_metric": first_m,
    "last_metric": last_m,
    "files": files_sha,
}
out_p = run_dir / "summary.json"
out_p.write_text(json.dumps(summary, indent=2))
print("SUMMARY_JSON=" + json.dumps(summary), flush=True)
