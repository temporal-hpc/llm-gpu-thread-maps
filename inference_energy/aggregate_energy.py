#!/usr/bin/env python3
"""Per-cell inference energy from the energy pass (inference_energy/energy.sh).

Each energy_logs/<cell>.smi has one line per GPU and poll (nvidia-smi every 100 ms):
"timestamp, index, power.draw". A poll is the group of lines from GPU 0 to the last
GPU; its power is the sum over GPUs and its time the timestamp of GPU 0. Energy is the
trapezoidal integral of that sum between the start and the end of the request, taken
from energy_times.txt (last line of each cell, so a repeated cell replaces the first).

Usage: python3 inference_energy/aggregate_energy.py [run dir] [out.csv]
       run dir holds energy_logs/ and energy_times.txt (default results/);
       out.csv defaults to data/inference_energy.csv
"""
import csv, os, sys, time
from datetime import datetime

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "results")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(REPO, "data", "inference_energy.csv")
MODELS = ["deepseek-r1:70b", "gemma3:12b", "gemma3:27b", "gpt-oss:120b", "gpt-oss:20b",
          "llama3.3", "llama4", "mistral-nemo", "nemotron:70b", "qwen3:235b", "qwen3:32b"]

win = {}
for line in open(os.path.join(ROOT, "energy_times.txt")):
    b, s, e = line.split()
    win[b] = (float(s), float(e))

def polls(path):
    cur, t0 = [], None
    for line in open(path):
        p = [x.strip() for x in line.split(",")]
        if len(p) != 3 or not p[2].replace(".", "", 1).isdigit():
            continue
        ts = time.mktime(datetime.strptime(p[0], "%Y/%m/%d %H:%M:%S.%f").timetuple()) + int(p[0][-3:]) / 1000
        if p[1] == "0" and cur:
            yield t0, sum(cur); cur = []
        if p[1] == "0":
            t0 = ts
        cur.append(float(p[2]))
    if cur:
        yield t0, sum(cur)

rows = []
for b in sorted(win):
    s, e = win[b]
    pts = [(t, w) for t, w in polls(os.path.join(ROOT, "energy_logs", b + ".smi")) if s <= t <= e]
    if len(pts) < 2:
        print("too few samples:", b); continue
    en = sum((t1 - t0) * (w0 + w1) / 2 for (t0, w0), (t1, w1) in zip(pts, pts[1:]))
    # extend the first and last sample to the request boundaries
    en += (pts[0][0] - s) * pts[0][1] + (e - pts[-1][0]) * pts[-1][1]
    body, st = b[len("energy_"):].rsplit("_st", 1)
    model = next(m for m in MODELS if body.endswith("_" + m.replace(":", "_")))
    rows.append([body[:-len(model) - 1], model, int(st), "%.4f" % en, "%.2f" % (en / (e - s)),
                 "%.4f" % (e - s), "%.2f" % max(w for _, w in pts)])

with open(OUT, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["Domain", "Model", "Stage", "Total Energy (J)", "Avg Power (W)", "Time (s)", "Peak Power (W)"])
    w.writerows(rows)
print("%d cells written to %s" % (len(rows), OUT))
