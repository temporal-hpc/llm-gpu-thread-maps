#!/usr/bin/env python3
"""Write the ground truth of the 2D Sierpinski gasket in recursive order.

Index n is read in base 3, least significant digit first; digit i selects one
of the three sub-triangles of level i, with offsets (0,0), (0,1) and (1,1)
scaled by 2^i. The file lists the 3^13 = 1,594,323 points of level 13 in the
format of the other domain files. It is the file distributed in the release.

Usage: python3 evaluation/make_gasket_domain.py [out.txt]
"""
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "domains", "2D_Triangulo_Sierpinski.txt")
V = ((0, 0), (0, 1), (1, 1))
with open(out, "w") as f:
    for n in range(3**13):
        x = y = 0; k = n; s = 1
        while k:
            k, d = divmod(k, 3); x += V[d][0] * s; y += V[d][1] * s; s *= 2
        f.write("Thread %d -> Coordenadas: (%d, %d)\n" % (n, x, y))
