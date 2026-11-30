"""Runs fit_spiral.py with its built-in profiler (FIT_SPIRAL_TORCH_PROFILE=1) shifted past the JIT warm-up.

The original profiler records steps 7 to 8 (wait=5, warmup=2, active=2), in the middle of the cold JIT. Here:
wait=300, warmup=5, active=3 (steps 305 to 307). Only the schedule changes: the text of fit_spiral.py is copied to
fit_spiral_tp.py (current directory) with this single substitution; the villa repository is not modified.
Chrome trace written by the fit to <out_path>/profile.out (CPU + CUDA, shapes, stacks).
"""
import os
import runpy
import sys

OLD = "schedule=torch.profiler.schedule(wait=5, warmup=2, active=2, repeat=1)"
NEW = "schedule=torch.profiler.schedule(wait=300, warmup=5, active=3, repeat=1)"

if __name__ == "__main__":
    src = open("fit_spiral.py", encoding="utf-8").read()
    if src.count(OLD) != 1:
        print("TORCHPROF_FATAL: profiler schedule not found or found several times", flush=True)
        sys.exit(3)
    with open("fit_spiral_tp.py", "w", encoding="utf-8") as f:
        f.write(src.replace(OLD, NEW))
    os.environ["FIT_SPIRAL_TORCH_PROFILE"] = "1"
    sys.argv = ["fit_spiral.py"] + sys.argv[1:]
    sys.path.insert(0, os.getcwd())
    runpy.run_path("fit_spiral_tp.py", run_name="__main__")
