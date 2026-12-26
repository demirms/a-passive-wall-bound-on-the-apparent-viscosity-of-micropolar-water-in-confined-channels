"""Reading error that would be needed to move a water point below the 299 K bound.

Data: data/water_viscosity_data_public.csv (89 water rows). Bound B = 1 + 0.17/0.70; its standard error 0.055
(bound_md_uncertainty_output.txt, 299 K). Reading uncertainty of a figure point: 0.01-0.03 in the viscosity ratio
(paper); 0.03 is used here as the largest value. Output: check_reading_error_threshold_output.txt
"""
import csv
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BOUND = 1 + 0.17 / 0.70
SE_B = 0.055
READ = 0.03
SEED, NS = 1, 100000
OUT = []


def P(s=""):
    print(s, flush=True)
    OUT.append(s)


rows = [r for r in csv.DictReader(open(os.path.join(HERE, "data", "water_viscosity_data_public.csv"), encoding="utf-8"))
        if r["in_89_water_rows"] == "yes"]
v = np.array([float(r["eta_ratio"]) for r in rows])
u = np.array([float(r["eta_ratio_unc"]) for r in rows])
fig = np.array([r["data_origin"].startswith("figure read") for r in rows])
above = v > BOUND
assert len(rows) == 89 and above.sum() == 24
P(f"water rows {len(rows)}; above the 299 K bound {BOUND:.6f}: {above.sum()} (figure-read {int((above & fig).sum())}, "
  f"text or table {int((above & ~fig).sum())}); median enhancement of rows > 1: {np.median(v[v > 1] - 1):.3f}")

P("\n1. Threshold reading error = measured - bound, for every row above the bound")
P("   'conservative': measured - stated uncertainty - 2 x 0.03 compared with bound + 2 SE = %.3f" % (BOUND + 2 * SE_B))
P(f"   {'id':5s} {'source':14s} {'size nm':>8s} {'origin':7s} {'meas':>6s} {'unc':>6s} {'thresh':>6s} {'/0.03':>6s} {'/unc':>6s} {'cons.':>6s} {'passes':>6s}")
cons = v - u - 2 * READ
for i in sorted(np.where(above)[0], key=lambda i: v[i]):
    r = rows[i]
    m = v[i] - BOUND
    P(f"   {r['id']:5s} {r['source']:14s} {float(r['size_value_nm']):8.1f} {'figure' if fig[i] else 'text':7s} {v[i]:6.3f} {u[i]:6.3f} "
      f"{m:6.3f} {m / READ if fig[i] else float('nan'):6.1f} {m / u[i]:6.1f} {cons[i]:6.3f} {'yes' if cons[i] > BOUND + 2 * SE_B else 'no':>6s}")
P("   ('/0.03' is nan where the value is not read from a figure.)")

sq = np.array([r["id"] in ("R034", "R035", "R036", "R072", "R073", "R080", "R081") for r in rows])
tu = np.array([r["id"] in ("R001", "R002", "R003") for r in rows])
assert sq.sum() == 7 and tu.sum() == 3 and above[sq].all() and above[tu].all()
ok = cons > BOUND + 2 * SE_B
P(f"   conservative test passed: {int((ok & above).sum())} of 24; squares {int(ok[sq].sum())} of 7 (lowest {cons[sq].min():.3f}); "
  f"narrow tubes {int(ok[tu].sum())} of 3 (lowest {cons[tu].min():.3f}, highest {cons[tu].max():.3f}); "
  f"above the bound 1.243 itself: {int((cons > BOUND)[above].sum())} of 24, narrow tubes {int((cons > BOUND)[tu].sum())} of 3")

P("\n2. All readings shifted down by delta (rows above the bound, of 24)")
P(f"   {'delta':>6s} {'figure rows shifted':>20s} {'all rows shifted':>17s} {'squares':>8s} {'tubes':>6s}")
for d in (0.01, 0.032, 0.05, 0.10):
    a = (v - d * fig) > BOUND
    b = (v - d) > BOUND
    P(f"   {d:6.3f} {int((a & above).sum()):20d} {int((b & above).sum()):17d} {int(a[sq].sum()):8d} {int(a[tu].sum()):6d}")

P(f"\n3. Random independent errors, {NS} samples, seed {SEED}: rows above the bound (of 89)")
rng = np.random.default_rng(SEED)
for lab, sd in (("normal, sd 0.03 on figure-read rows only", READ * fig), ("normal, sd = stated uncertainty, all rows", u)):
    s = v + rng.standard_normal((NS, len(v))) * sd
    a = s > BOUND
    n = a.sum(axis=1)
    keep = a[:, above].sum(axis=1)
    lo, md, hi = np.percentile(n, [2.5, 50, 97.5])
    P(f"   {lab}: count median {md:.0f}, 95 % range {lo:.0f}-{hi:.0f}, min {n.min()}, max {n.max()}; of the 24, median {np.median(keep):.0f} stay, min {keep.min()}")
    P(f"      fraction of samples with all 7 squares above: {a[:, sq].all(axis=1).mean():.5f}; all 3 narrow tubes above: {a[:, tu].all(axis=1).mean():.5f}")

with open(os.path.join(HERE, "check_reading_error_threshold_output.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
