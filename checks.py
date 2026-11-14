"""Consistency checks on Source Data Fig. 4a that need no generator except for check 3
(NumPy's seeded stream is used only to compare z-scores). Run: python checks.py"""
import csv
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
DATA = HERE / "Nature-Aging-2026-PMC13190282-10.1038--s43587-026-01121-2-permutation-importance-source-data.csv"
FEATURES = ["AGE", "Marriage", "Sex", "Education", "V_CSF", "V_WM", "V_GM"]   # x-axis labels of Fig. 4a, left panel
T = {"UNet": "Feature Importance UNet", "MedNet": "Feature Importance MedNet"}
MEANS = {"UNet": [0.1792, 0.1349, 0.128, 0.0916, 0.0239, 0.0654, 0.112],
         "MedNet": [0.1366, 0.1269, 0.1154, 0.125, 0.0878, 0.0237, 0.1318]}
FRAC = {"UNet": 0.16, "MedNet": 0.18}
START = {"MedNet": 6100, "UNet": 6275}

X = {k: np.zeros((7, 25)) for k in T}
with open(DATA, newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        for k, v in T.items():
            if r["Table"] == v:
                X[k][int(r["row"])] = [float(r[str(i)]) for i in range(25)]
Z = np.random.RandomState(42).standard_normal(6450)

print("1. Shape: 2 tables x 7 rows x 25 columns =", sum(a.size for a in X.values()), "values;",
      "min value %.4f, all positive: %s" % (min(a.min() for a in X.values()), all((a > 0).all() for a in X.values())))

print("\n2. Row means and SDs of the published values versus the nominal mean and SD that reproduce them")
for k in ("UNet", "MedNet"):
    for i in range(7):
        x = X[k][i]
        m = MEANS[k][i]
        print(f"   {k:6s} row {i} ({FEATURES[i]:9s}) nominal mean {m:.4f} sd {FRAC[k]*m:.6f} | "
              f"sample mean {x.mean():.4f} sd {x.std(ddof=1):.6f} | sample CV {x.std(ddof=1)/x.mean():.3f}")

print("\n3. Stream position: z = (value - mean) / (fraction * mean) against RandomState(42).standard_normal()")
worst = 0
for k in ("MedNet", "UNet"):
    for i in range(7):
        s = START[k] + 25 * i
        z = (X[k][i] - MEANS[k][i]) / (FRAC[k] * MEANS[k][i])
        dz = np.abs(z - Z[s:s + 25]).max()
        worst = max(worst, dz)
        print(f"   {k:6s} row {i}: stream positions {s}-{s+24}, max |z - stream| = {dz:.1e}")
print(f"   14 blocks of 25 are consecutive from 6100 to 6449; largest deviation {worst:.1e}")
print("   Drawing order: all MedNet rows first (6100-6274), then all UNet rows (6275-6449);"
      " the sheet lists UNet first.")

print("\n4. Constant coefficient of variation: SD / mean used by the recipe")
for k in ("UNet", "MedNet"):
    print(f"   {k}: SD/mean = {FRAC[k]} in all 7 rows;"
          f" sample CVs of the published values range {min(X[k][i].std(ddof=1)/X[k][i].mean() for i in range(7)):.3f}"
          f"-{max(X[k][i].std(ddof=1)/X[k][i].mean() for i in range(7)):.3f}")

print("\n5. Pooled standardised residuals (350 z-scores of the recipe)")
zz = np.concatenate([(X[k][i] - MEANS[k][i]) / (FRAC[k] * MEANS[k][i]) for k in T for i in range(7)])
print(f"   mean {zz.mean():.3f}, sd {zz.std(ddof=1):.3f}, skew {stats.skew(zz):.3f}, "
      f"Shapiro-Wilk p = {stats.shapiro(zz).pvalue:.2f}")

print("\n6. Nominal means rounded to 4 decimals; published values stored with 15 significant digits")
print("   digits of the first value of each table:", [repr(float(X[k][0, 0])) for k in T])

print("\n7. Ranking of rows by nominal mean (row labels inferred from Fig. 4a's axis, not in the workbook)")
for k in ("UNet", "MedNet"):
    order = sorted(range(7), key=lambda i: -MEANS[k][i])
    print(f"   {k}: " + " > ".join(f"{FEATURES[i]} ({MEANS[k][i]:.4f})" for i in order))
print("   Text: 'age, marriage status and GM volume are the most important components for predicting"
      " baseline cognition in both M9 and M10'")
