"""x, y, z bounds (full resolution) of the control points of the Paris 4 umbilicus.json.
Usage (from the repository root): python -I -X utf8 analysis/umbilicus_range.py [umbilicus.json]
Default: logs/inputs-small/umbilicus.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
path = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "logs" / "inputs-small" / "umbilicus.json")
d = json.load(open(path))
cp = d['control_points']
print('other keys:', {k: v for k, v in d.items() if k != 'control_points'})
print('points:', len(cp))
for a in 'xyz':
    v = [p[a] for p in cp]
    print(a, min(v), max(v))
