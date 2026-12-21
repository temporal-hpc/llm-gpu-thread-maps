#!/usr/bin/env python3
"""Effect of the syntactic repair over the 1,188 responses (repair table of the
manuscript): number of responses under each verdict before and after the repair,
and the check that no response correct before the repair fails after it.

Usage: python3 evaluation/repair_summary.py   (reads data/passk_responses.csv)
"""
import collections, csv, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = list(csv.DictReader(open(os.path.join(ROOT, "data", "passk_responses.csv"))))


def verdict(r, side):
    return "CORRECT" if r["correct_" + side] == "1" else r["status_" + side]


LABEL = [("CORRECT", "Correct (Correctness)"), ("OK", "Ran, but incorrect mapping"),
         ("RUNTIME_ERROR", "Runtime error"), ("TIMEOUT", "Timeout (600 s)"),
         ("SYNTAX_ERROR", "Syntax error"), ("LOAD_ERROR", "Load error"),
         ("EMPTY_RESPONSE", "Empty response")]
raw = collections.Counter(verdict(r, "raw") for r in rows)
rep = collections.Counter(verdict(r, "repaired") for r in rows)
other = (set(raw) | set(rep)) - {k for k, _ in LABEL}

print("%-30s %6s %8s" % ("Verdict", "Raw", "Repaired"))
for k, name in LABEL + [(k, k) for k in sorted(other)]:
    print("%-30s %6d %8d" % (name, raw[k], rep[k]))
print("%-30s %6d %8d" % ("Total", sum(raw.values()), sum(rep.values())))
changed = sum(1 for r in rows if verdict(r, "raw") != verdict(r, "repaired"))
gained = sum(1 for r in rows if r["correct_raw"] == "0" and r["correct_repaired"] == "1")
lost = sum(1 for r in rows if r["correct_raw"] == "1" and r["correct_repaired"] == "0")
print("\nverdict changed by the repair: %d; correct only after the repair: %d; "
      "correct before and not after: %d" % (changed, gained, lost))
