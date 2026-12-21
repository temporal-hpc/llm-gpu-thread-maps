#!/usr/bin/env python3
"""Grade one response: Correctness and Domain Coverage.

Correctness: for every complete level N of the domain listed in LEVELS, the set
{map_to_coordinates(0), ..., map_to_coordinates(N - 1)} must be exactly the
domain of that size, that is, N distinct points and none outside the domain.
The order in which the indices visit the domain is not checked, since any
bijection is a valid thread map. Domain Coverage is the fraction of the points
of the largest level that the function produces; it tells how far an incorrect
response is from the domain. A function that does not finish within
TIME_LIMIT seconds (default 600) is a failure.

MODE=repaired (default) grades the code after the syntactic repair of repair.py.
MODE=raw grades the code as the model emitted it: the first fenced block of the
response, or the whole response if it has none.

The record also keeps diagnostics that do not change the verdict: whether the
order equals the ground truth (ordered) and, for correct responses, the growth
of the cost per call between n = 1e4 and n = 1e7 (slope of log t / log n).

Usage: [MODE=raw] python3 evaluation/grade.py responses/<name>.txt
       writes graded/<MODE>/<name>.json
"""
import sys, os, re, json, math, signal, time, itertools, functools, resource
from typing import Tuple, List, Dict, Any, Set, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import repair as R

LEVELS = {"2D_Triangular": [36, 8256, 524800],
          "3D_Triangular": [120, 11480, 573800],
          "2D_Triangulo_Sierpinski": [3**4, 3**8, 3**12],
          "2D_Alfombra_Sierpinski": [8**2, 8**4, 8**6],
          "3D_Piramide_Sierpinski": [4**3, 4**6, 4**9],
          "3D_Menger_Sponge": [20, 400, 8000, 160000]}
MODE = os.environ.get("MODE", "repaired")
LIMIT = int(os.environ.get("TIME_LIMIT", "600"))
OUT_DIR = os.environ.get("OUT_DIR", os.path.join(ROOT, "graded", MODE))
DOMAINS = os.environ.get("DOMAINS", os.path.join(ROOT, "domains"))
resource.setrlimit(resource.RLIMIT_AS, (3 << 30, 3 << 30))

path = sys.argv[1]; base = os.path.basename(path)[:-4]
dom, model, st, rep = base.split("__")
rec = {"file": base, "domain": dom, "model": model.replace("_", ":", 1),
       "samples": int(st[2:]), "rep": rep, "mode": MODE}


def out():
    os.makedirs(OUT_DIR, exist_ok=True)
    json.dump(rec, open(os.path.join(OUT_DIR, base + ".json"), "w")); os._exit(0)


content = open(path, encoding="utf-8", errors="replace").read() if os.path.exists(path) else ""
if not content.strip(): rec["status"] = "EMPTY_RESPONSE"; out()
if MODE == "raw":
    m = re.search(r"```(?:python)?\s*\n(.*?)```", content, re.DOTALL)
    code = (m.group(1) if m else content).strip()
else:
    code, log = R.repair(content)
    if not code: rec["status"] = "NO_CODE"; out()
rec["lines"] = len(code.splitlines())

levels = LEVELS[dom]; NMAX = levels[-1]
gt = []
with open(os.path.join(DOMAINS, dom + ".txt")) as f:
    for i, l in enumerate(f):
        if i >= NMAX: break
        gt.append(tuple(int(v) for v in re.findall(r"-?\d+", l.split("->")[1])))


class TO(Exception): pass
def _to(*a): raise TO()
signal.signal(signal.SIGALRM, _to)
def bad(*a, **k): raise RuntimeError("exit()")


g = {"__builtins__": __builtins__, "math": math, "itertools": itertools, "functools": functools,
     "Tuple": Tuple, "List": List, "Dict": Dict, "Any": Any, "Set": Set, "Optional": Optional,
     "exit": bad, "quit": bad}
signal.alarm(20)
try:
    exec(compile(code, "<model>", "exec"), g); fn = g.get("map_to_coordinates"); signal.alarm(0)
except TO: rec["status"] = "LOAD_TIMEOUT"; out()
except SyntaxError as e:
    signal.alarm(0); rec["note"] = repr(e)[:120]
    rec["status"] = "SYNTAX_ERROR" if MODE == "raw" else "LOAD_ERROR"; out()
except BaseException as e: signal.alarm(0); rec["status"] = "LOAD_ERROR"; rec["note"] = repr(e)[:120]; out()
if not callable(fn): rec["status"] = "NO_FUNCTION"; out()

rec["levels"] = []; ordered = True; seen = set(); n = 0; status = "OK"
if LIMIT: signal.alarm(LIMIT)
try:
    for N in levels:
        while n < N:
            p = tuple(int(v) for v in fn(n))
            if ordered and p != gt[n]: ordered = False; rec["first_order_diff"] = n
            seen.add(p); n += 1
        target = set(gt[:N])
        rec["levels"].append({"N": N, "distinct": len(seen), "inside": len(seen & target), "ok": seen == target})
    signal.alarm(0)
except TO: status = "TIMEOUT"; rec["reached"] = n
except MemoryError: signal.alarm(0); status = "MEMORY"; rec["reached"] = n
except BaseException as e: signal.alarm(0); status = "RUNTIME_ERROR"; rec["note"] = repr(e)[:120]; rec["reached"] = n
rec["status"] = status
rec["correct"] = status == "OK" and all(l["ok"] for l in rec["levels"])
rec["ordered"] = bool(ordered and status == "OK")
if rec["levels"]:
    last = rec["levels"][-1]; rec["coverage"] = last["inside"] / last["N"]

if rec["correct"]:
    def cost(n0):
        k = 0; t = time.perf_counter()
        while True:
            for i in range(20): fn(n0 + k); k += 1
            d = time.perf_counter() - t
            if d > 0.2 or k >= 2000: return d / k
    signal.alarm(120)
    try:
        a = cost(10**4); b = cost(10**7); signal.alarm(0)
        rec["us_at_1e4"] = round(a * 1e6, 2); rec["us_at_1e7"] = round(b * 1e6, 2)
        rec["slope"] = round(math.log(b / a) / math.log(1000), 3)
    except BaseException as e:
        signal.alarm(0); rec["slope"] = None; rec["slope_note"] = repr(e)[:80]
out()
