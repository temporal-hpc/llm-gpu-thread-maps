#!/usr/bin/env python3
"""Median and range over the runs of bench.cu (or bench_ref32.cu).
Usage: python3 gpu/summarize.py data/gpu_benchmark_A100_raw.txt > data/gpu_benchmark_summary.txt"""
import collections, statistics, sys

rows, order, dom = collections.defaultdict(list), [], None
for line in open(sys.argv[1]):
    if line.startswith(">>> "):
        dom = line[4:].split(" | ")[0].strip()
    elif dom and " | " in line and not line.startswith("Row"):
        p = [x.strip() for x in line.split(" | ")]
        if len(p) == 7:
            key = (dom, p[0])
            if key not in rows: order.append(key)
            rows[key].append((float(p[1]), float(p[4]), float(p[5])))

def f(v, w, d):
    return "%*.*f [%*.*f-%*.*f]" % (w, d, statistics.median(v), w - 1, d, min(v), w - 1, d, max(v))
for key in order:
    v = rows[key]
    t, w, j = zip(*v)
    print("%-22s %-34s n=%d  time %s  W %s  J %s" % (key[0], key[1], len(v), f(t, 9, 3), f(w, 6, 1), f(j, 8, 3)))
