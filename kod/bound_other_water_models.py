"""Sensitivity of the passive-wall bound 1 + eta_r/eta0 to a second water model (TIP4P).

Inputs (all in mPa s):
  eta_r = 0.19 +- 0.04   vortex viscosity, Bertolini & Tani (1995), Phys. Rev. E 52, 1699,
                         p. 1707 (temperature not stated in that sentence; Hansen et al.
                         (2010) Table II caption quotes it at 245 K and 298 K).
  eta0  = 0.47 +- 0.07 (298 K), 2.14 +- 0.2 (245 K): same source, Table II, Green-Kubo.
  eta0  = 0.494 (298 K, no uncertainty given): Gonzalez & Abascal (2010), Table I.
  SPC/Fw, 299 K: eta0 = 0.70 +- 0.10, eta_r = 0.17 +- 0.03 (Hansen et al. 2010, Table II).
Assumptions: the quoted "+-" values are standard errors (not defined in Bertolini & Tani),
zero covariance, first-order propagation; eta_r of Bertolini & Tani follows the same
convention as Hansen's Eq. (1) (not verifiable from the 1995 paper itself).
Data: data/water_viscosity_data_public.csv. Output: bound_other_water_models_output.txt
"""
import csv
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ER, SR = 0.19, 0.04
CASES = [("TIP4P 298 K, eta0 same source (primary)", 0.47, 0.07, ER, SR),
         ("TIP4P 298 K, eta0 Gonzalez-Abascal (eta0 error not given, set 0)", 0.494, 0.0, ER, SR),
         ("TIP4P 245 K, eta0 same source", 2.14, 0.2, ER, SR),
         ("SPC/Fw 299 K (reference)", 0.70, 0.10, 0.17, 0.03)]
rows = {r["id"]: r for r in csv.DictReader(open(HERE / "data" / "water_viscosity_data_public.csv", encoding="utf-8"))}
TUBES = ["R001", "R002", "R003"]
SQUARES = ["R034", "R035", "R036", "R072", "R073", "R080", "R081"]
val = lambda i: float(rows[i]["eta_ratio"])
unc = lambda i: float(rows[i]["eta_ratio_unc"])
low_t, high_t = min(TUBES, key=val), max(TUBES, key=val)
low_s = min(SQUARES, key=val)
GROUPS = [("narrow tube, lowest", low_t), ("narrow tube, highest", high_t), ("square, lowest", low_s)]
assert abs(val(low_t) - 1.339) < 1e-9 and abs(val(high_t) - 1.407) < 1e-9 and abs(val(low_s) - 1.763) < 1e-9
for i in TUBES + SQUARES:
    print(f"{i} {rows[i]['geometry']:22s} ratio {val(i):.3f} +- {unc(i):.4f}  T/C: {rows[i]['temperature_C']}")

print("\n(1) bound, standard error, position of data (z = (data - bound)/sqrt(se_data^2 + se_bound^2))")
for name, e0, s0, er, sr in CASES:
    x = er / e0
    se = x * math.hypot(s0 / e0, sr / er)
    b = 1 + x
    print(f"{name}: eta_r/eta0 = {x:.4f}; bound {b:.3f} +- {se:.3f}")
    for label, i in GROUPS:
        d = val(i) - b
        print(f"    {label:22s} {val(i):.3f}: data - bound = {d:+.3f}; z = {d / math.hypot(unc(i), se):+.2f}")
    print("    squares above bound:", sum(val(i) > b for i in SQUARES), "of", len(SQUARES),
          "; tubes above bound:", sum(val(i) > b for i in TUBES), "of", len(TUBES))

print("\n(2) ratio eta_r/eta0 needed for the bound to reach a value (= value - 1) and factor on each case")
for label, i in GROUPS:
    need = val(i) - 1
    print(f"{label}: need {need:.3f}; factor on eta_r: " +
          "; ".join(f"{n.split(',')[0]} {need / (er / e0):.2f}" for n, e0, _, er, _ in CASES))

print("\n(3) eta_r multiplied by m at fixed eta0: bound, tubes (of 3) and squares (of 7) still above")
for name, e0, _, er, _ in [CASES[0], CASES[3]]:
    print(name)
    for m in (0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10):
        b = 1 + m * er / e0
        print(f"    m={m:<4} bound {b:.3f}  tubes above {sum(val(i) > b for i in TUBES)}  squares above {sum(val(i) > b for i in SQUARES)}")
