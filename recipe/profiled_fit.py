"""Wrapper around fit_spiral.py with a stack sampler of the main thread (no ptrace, no py-spy).

Launched in place of fit_spiral.py (chain.sh: FIT_SCRIPT=/content/work/profiled_fit.py), inside spiral-fitting/.
Sampling window: from line PROF_START_LINES to line PROF_END_LINES of metrics.jsonl
(one line every 200 steps), hence after the JIT warm-up. Writes RUN/profile.json:
  - CPU of the main thread and of the whole process over the window (/proc/self/task/*/stat),
  - throughput over the window,
  - samples per "leaf" function (where the main thread is at that instant) and inclusive.
Sampling at 100 Hz through sys._current_frames(): a thread blocked in a C call that releases the GIL
(CUDA wait, .item(), synchronize) is seen at the calling Python line; this is not a GPU profile.
"""
import json
import os
import runpy
import sys
import threading
import time
import traceback
from collections import Counter
from pathlib import Path


def _lines(path):
    try:
        with open(path, "rb") as f:
            return sum(1 for _ in f)
    except OSError:
        return 0


def _ticks(tid):
    s = open(f"/proc/self/task/{tid}/stat").read().rsplit(")", 1)[1].split()
    return int(s[11]) + int(s[12])  # utime + stime


def _all_ticks():
    tot = 0
    for tid in os.listdir("/proc/self/task"):
        try:
            tot += _ticks(tid)
        except OSError:
            pass
    return tot


def sampler(run_dir, metrics, start_lines, end_lines, hz_sample, main_ident, main_native):
    try:
        while _lines(metrics) < start_lines:
            time.sleep(0.5)
        clk = os.sysconf("SC_CLK_TCK")
        t0, l0 = time.time(), _lines(metrics)
        c_main0, c_all0 = _ticks(main_native), _all_ticks()
        leaf, incl, n = Counter(), Counter(), 0
        while _lines(metrics) < end_lines:
            fr = sys._current_frames().get(main_ident)
            if fr is not None:
                stack, g = [], fr
                while g is not None and len(stack) < 40:
                    stack.append(f"{Path(g.f_code.co_filename).name}:{g.f_code.co_name}:{g.f_lineno}")
                    g = g.f_back
                leaf[stack[0]] += 1
                seen = set()
                for s in stack:
                    fn = s.rsplit(":", 1)[0]
                    if fn not in seen:
                        incl[fn] += 1
                        seen.add(fn)
                n += 1
            time.sleep(1.0 / hz_sample)
        wall, l1 = time.time() - t0, _lines(metrics)
        c_main1, c_all1 = _ticks(main_native), _all_ticks()
        out = {
            "window_wall_s": wall, "metric_lines": [l0, l1], "samples": n,
            "main_thread_cpu_frac": (c_main1 - c_main0) / clk / wall,
            "process_cpu_cores": (c_all1 - c_all0) / clk / wall,
            "threads": len(os.listdir("/proc/self/task")),
            "leaf_top40": leaf.most_common(40), "inclusive_top40": incl.most_common(40),
        }
        (Path(run_dir) / "profile.json").write_text(json.dumps(out, indent=1))
        print("PROFILE_DONE", json.dumps({k: out[k] for k in ("window_wall_s", "samples", "main_thread_cpu_frac", "process_cpu_cores")}), flush=True)
    except Exception:
        (Path(run_dir) / "profile.err").write_text(traceback.format_exc())


if __name__ == "__main__":
    run_dir = os.environ["FIT_SPIRAL_RUN_DIR"]
    metrics = os.environ["FIT_SPIRAL_METRICS_HISTORY"]
    start = int(os.environ.get("PROF_START_LINES", "4"))
    end = int(os.environ.get("PROF_END_LINES", "16"))
    th = threading.Thread(
        target=sampler,
        args=(run_dir, metrics, start, end, 100, threading.main_thread().ident, threading.main_thread().native_id),
        daemon=True,
    )
    th.start()
    sys.argv = ["fit_spiral.py"] + sys.argv[1:]
    sys.path.insert(0, os.getcwd())
    runpy.run_path("fit_spiral.py", run_name="__main__")
