"""L4 matrix: FP64/FP32 x without/with predicted normals, seed 1 (10,001 steps, z window [7000, 7200)).

Usage (from the repository root): python analysis/analyze_l4_matrix.py [runs folder]
Default runs folder: <repository root>/logs/chain-L4/runs
"""
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
base = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "logs" / "chain-L4" / "runs"
for name in ["full_fp64_nonorm", "full_fp32_nonorm", "full_fp64_norm", "full_fp32_norm"]:
    d = base / name
    s = json.loads((d / "summary.json").read_text())
    log = (d / "run.log").read_text(errors="replace")
    t_txt = (d / "time.txt").read_text(errors="replace") if (d / "time.txt").exists() else ""
    rss_m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", t_txt)
    rss_gib = round(int(rss_m.group(1)) / (1024 * 1024), 2) if rss_m else None

    # Parse Optimizing progress lines to get pure optimization time (step 2000 -> 10000 or last)
    opt_lines = re.findall(r"PROGRESS Optimizing — ([\d,]+)/10,001 iterations .*?elapsed (?:(\d+)m )?(\d+)s", log)
    pts = []
    for it_s, m_s, s_s in opt_lines:
        it = int(it_s.replace(",", ""))
        sec = (int(m_s) * 60 if m_s else 0) + int(s_s)
        pts.append((it, sec))
    steady_its = None
    if len(pts) >= 2:
        p1 = next((p for p in pts if p[0] >= 2000), pts[0])
        p2 = pts[-1]
        if p2[1] > p1[1] and p2[0] > p1[0]:
            steady_its = round((p2[0] - p1[0]) / (p2[1] - p1[1]), 2)
    last_opt = pts[-1] if pts else None

    pcl_m = re.search(r"satisfied_unattached_pcls = (\d+/\d+ \([^)]+\))", log)
    pt_m = re.search(r"satisfied_unattached_pcl_points = (\d+/\d+ \([^)]+\))", log)
    lm = s["last_metric"]["metrics"]
    print(f"=== {name} ===")
    print(f"  rc={s['fit_code']} wall={s['fit_duration_s']}s last_opt={last_opt} steady_it_s={steady_its} vram_mib={s['vram_peak_mib']} rss_gib={rss_gib}")
    print(f"  loss10k={lm['total_loss']:.2f} umb={lm['umbilicus_loss']:.4f} sym={lm['sym_dirichlet_loss']:.2f} norm={lm.get('dense_normals_loss')} nonfin={lm['nonfinite_grad_steps']}")
    print(f"  pcls={pcl_m.group(1) if pcl_m else None} | pts={pt_m.group(1) if pt_m else None}")
