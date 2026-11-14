"""Regenerate the 350 values of Source Data Fig. 4a (sheet "4a") of Ma et al., Nature Aging 2026,
with NumPy only, and compare every cell with the published workbook (transcribed in the CSV).

One program, seeded once: np.random.seed(42); 6,100 standard normals are drawn first (what they
were used for is unknown); then, per row, 25 draws of N(mean, (f*mean)^2) with f = 0.18 (MedNet) or 0.16 (UNet), first the 7 rows of
the "MedNet" table, then the 7 rows of the "UNet" table.

Writes compare.csv (published, generated, diff) and exits non-zero on any mismatch.
"""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "Nature-Aging-2026-PMC13190282-10.1038--s43587-026-01121-2-permutation-importance-source-data.csv"
TOL = 1e-12   # the workbook stores 15 significant digits

# Mean of each row (4 decimals); the SD is a fixed fraction of the mean:
# 0.18 x mean for the MedNet table, 0.16 x mean for the UNet table.
MEANS = {
    "Feature Importance MedNet": [0.1366, 0.1269, 0.1154, 0.125, 0.0878, 0.0237, 0.1318],
    "Feature Importance UNet":   [0.1792, 0.1349, 0.128, 0.0916, 0.0239, 0.0654, 0.112],
}
SD_FRAC = {"Feature Importance MedNet": 0.18, "Feature Importance UNet": 0.16}
N_SKIP = 6100     # normals drawn before the first row of the first table
N_ITER = 25       # "for 25 iterations"

np.random.seed(42)
np.random.standard_normal(N_SKIP)          # unexplained earlier draws
GEN = {}
for table in ("Feature Importance MedNet", "Feature Importance UNet"):   # drawing order
    for row, m in enumerate(MEANS[table]):
        GEN[(table, row)] = np.random.normal(m, SD_FRAC[table] * m, N_ITER)

pub = {}
with open(DATA, newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        pub[(r["Table"], int(r["row"]))] = [float(r[str(i)]) for i in range(N_ITER)]

out, ok, n = [], 0, 0
per_table = {}
for table in ("Feature Importance UNet", "Feature Importance MedNet"):     # sheet order
    for row in range(7):
        for it in range(N_ITER):
            p, g = pub[(table, row)][it], float(GEN[(table, row)][it])
            d = p - g
            hit = abs(d) <= TOL
            ok += hit
            n += 1
            per_table.setdefault(table, [0, 0])
            per_table[table][0] += hit
            per_table[table][1] += 1
            out.append({"table": table, "row": row, "iteration": it, "published": repr(p),
                        "generated": repr(g), "diff": "0" if d == 0 else f"{d:.2e}"})

with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, list(out[0]))
    w.writeheader()
    w.writerows(out)
for t, (a, b) in per_table.items():
    print(f"{t}: {a} of {b} cells reproduced")
print(f"largest |published - generated| = {max(abs(float(r['published']) - float(r['generated'])) for r in out):.2e}")
print(f"\n{ok} of {n} cells reproduced.")
sys.exit(0 if ok == n else 1)
