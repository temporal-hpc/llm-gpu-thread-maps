#!/usr/bin/env python3
"""Collect the graded JSON files into the CSV files of data/.

  passk_responses.csv  one row per response (1,188): verdict before and after
                       the repair, Domain Coverage, and whether the order
                       equals the ground truth
  passk_cells.csv      one row per (model, domain, samples) cell (198): correct
                       samples out of 5, greedy pass, pass@k and the best
                       Domain Coverage of the five samples

Usage: python3 evaluation/aggregate.py [--graded graded] [--out data]
"""
import argparse, csv, glob, json, os
from math import comb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--graded", default=os.path.join(ROOT, "graded"))
ap.add_argument("--out", default=os.path.join(ROOT, "data"))
a = ap.parse_args()

MODELS = ["deepseek-r1:70b", "gemma3:12b", "gemma3:27b", "gpt-oss:120b", "gpt-oss:20b", "llama3.3",
          "llama4", "mistral-nemo", "nemotron:70b", "qwen3:235b", "qwen3:32b"]
DOMS = ["2D_Triangular", "3D_Triangular", "2D_Triangulo_Sierpinski",
        "2D_Alfombra_Sierpinski", "3D_Piramide_Sierpinski", "3D_Menger_Sponge"]


def load(sub):
    d = {}
    for p in glob.glob(os.path.join(a.graded, sub, "*.json")):
        r = json.load(open(p)); d[r["file"]] = r
    return d


def pass_at_k(c, n, k):
    return 1.0 if n - c < k else 1.0 - comb(n - c, k) / comb(n, k)


rep, raw = load("repaired"), load("raw")

# A grader killed from outside (a call that cannot be interrupted, or out of
# memory) leaves no JSON; that response is recorded as a timeout.
names = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(ROOT, "responses", "*.txt")))
if len(names) != 1188:
    raise SystemExit("expected 1188 responses, found %d" % len(names))
for f in names:
    for table, name in ((raw, "raw"), (rep, "repaired")):
        if f not in table:
            print("no grade for %s (%s): recorded as a timeout" % (f, name))
            table[f] = {"file": f, "status": "TIMEOUT", "correct": False}
os.makedirs(a.out, exist_ok=True)

rows = []
for f in names:
    x, y = rep[f], raw[f]
    dom, model, st, r = f.split("__")
    rows.append(dict(domain=dom, model=model.replace("_", ":", 1), samples=int(st[2:]), rep=r,
                     correct_repaired=int(bool(x.get("correct"))), status_repaired=x["status"],
                     correct_raw=int(bool(y.get("correct"))), status_raw=y["status"],
                     coverage="%.6f" % (x.get("coverage") or 0.0), ordered=int(bool(x.get("ordered"))),
                     note=(x.get("note") or "")[:120]))
with open(os.path.join(a.out, "passk_responses.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

cells = []
for m in MODELS:
    for d in DOMS:
        for s in (20, 50, 100):
            key = lambda r: "%s__%s__st%d__%s" % (d, m.replace(":", "_"), s, r)
            c = sum(1 for r in "12345" if rep[key(r)].get("correct"))
            cr = sum(1 for r in "12345" if raw[key(r)].get("correct"))
            cov = max(rep[key(r)].get("coverage") or 0.0 for r in "12345")
            cells.append({"model": m, "domain": d, "samples": s, "c_of_5": c,
                          "greedy": int(bool(rep[key("greedy")].get("correct"))),
                          "pass@1": round(pass_at_k(c, 5, 1), 4),
                          "pass@3": round(pass_at_k(c, 5, 3), 4),
                          "pass@5": round(pass_at_k(c, 5, 5), 4),
                          "best_coverage": "%.6f" % cov, "c_of_5_raw": cr})
with open(os.path.join(a.out, "passk_cells.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(cells[0].keys())); w.writeheader(); w.writerows(cells)

print("correct after repair: %d, before: %d, of %d responses"
      % (sum(r["correct_repaired"] for r in rows), sum(r["correct_raw"] for r in rows), len(rows)))
