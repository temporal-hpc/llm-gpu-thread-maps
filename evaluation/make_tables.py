#!/usr/bin/env python3
"""Print the body of the six per-domain accuracy tables of the manuscript in LaTeX.

Each cell gives the number of the five sampled responses that are correct
under Correctness, with a dagger when the greedy pass is also correct, and the
Domain Coverage of the best of the five samples.

Usage: python3 evaluation/make_tables.py   (reads data/passk_cells.csv)
"""
import csv, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cells = {(r["domain"], r["model"], int(r["samples"])): r
         for r in csv.DictReader(open(os.path.join(ROOT, "data", "passk_cells.csv")))}
MODELS = [("deepseek-r1:70b", "R1:70b"), ("gemma3:12b", "Gem3:12b"), ("gemma3:27b", "Gem3:27b"),
          ("gpt-oss:120b", "OSS:120b"), ("gpt-oss:20b", "OSS:20b"), ("llama3.3", "Lla3.3:70b"),
          ("llama4", "Lla4:16x17b"), ("mistral-nemo", "Mist-N:12b"), ("nemotron:70b", "Nemo:70b"),
          ("qwen3:235b", "Qw3:235b"), ("qwen3:32b", "Qw3:32b")]
DOMS = [("2D_Triangular", "tab:2d_triangular"), ("2D_Triangulo_Sierpinski", "tab:2d_gasket"),
        ("2D_Alfombra_Sierpinski", "tab:2d_carpet"), ("3D_Triangular", "tab:3d_triangular"),
        ("3D_Piramide_Sierpinski", "tab:3d_pyramid"), ("3D_Menger_Sponge", "tab:3d_menger")]


def cell(d, m, s):
    r = cells[(d, m, s)]; c = int(r["c_of_5"])
    body = (r"\textbf{%d/5}" % c if c else "0/5") + (r"$^{\dagger}$" if r["greedy"] == "1" else "")
    return r"%s & %.1f\%%" % (body, 100 * float(r["best_coverage"]))


for dom, lab in DOMS:
    print("%% %s (%s)" % (dom, lab))
    for m, ab in MODELS:
        print("%s & %s \\\\" % (ab, " & ".join(cell(dom, m, s) for s in (20, 50, 100))))
    print()
