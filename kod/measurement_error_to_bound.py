"""Size error or blocked-channel fraction that would bring each square-channel value to the bulk value or to the bound.
Data: data/water_viscosity_data_public.csv. Output: measurement_error_to_bound_output.txt

Kazoe et al. [4, 5] measure the flow rate through parallel channels, Q = 4.5 D_h^4 dP/(128 mu L) (Eqs. (1)-(2) of [4]),
so the inferred viscosity scales as D_h^4, and as 1/(1 - phi) if a fraction phi of the channels carries no flow.
Li et al. [6] use the slope of dx^2/dt against the external pressure, 4.5 D_h^2/(64 mu) (Eq. (2), p. 2449), so the
inferred viscosity scales as D_h^2; the front of a filling channel does not depend on how many others are blocked.
"""
import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))
BOUND = 1 + 0.17 / 0.70
OUT = []


def P(s=""):
    print(s, flush=True)
    OUT.append(s)


data = {r["id"]: r for r in csv.DictReader(open(os.path.join(HERE, "data", "water_viscosity_data_public.csv"), encoding="utf-8"))}
SQ = [("R080", 4), ("R081", 4), ("R072", 4), ("R034", 2), ("R035", 2), ("R073", 4), ("R036", 2)]
P(f"targets: bulk value 1 and bound {BOUND:.6f} (299 K). D_true/D = (target/measured)^(1/p); phi = 1 - target/measured.")
P(f"{'id':5s} {'source':11s} {'D_h':>6s} {'+-':>3s} {'p':>2s} {'meas':>6s} {'unc':>6s} {'p dD/D %':>8s} | {'target':>6s} {'D_true nm':>9s} {'smaller %':>9s} {'x dD_h':>6s} {'blocked %':>10s}")
res = {}
for i, p in SQ:
    r = data[i]
    D, dD = float(r["size_value_nm"]), float(r["size_unc_nm"])
    m, um = float(r["eta_ratio"]), float(r["eta_ratio_unc"])
    assert m > BOUND
    for lab, t in (("bulk", 1.0), ("bound", BOUND)):
        Dt = D * (t / m) ** (1 / p)
        red = 100 * (1 - Dt / D)
        phi = 100 * (1 - t / m)
        res.setdefault((lab, p), []).append((red, phi, (D - Dt) / dD))
        P(f"{i:5s} {r['source']:11s} {D:6.0f} {dD:3.0f} {p:2d} {m:6.3f} {um:6.3f} {100 * p * dD / D:8.1f} | {lab:>6s} {Dt:9.1f} {red:9.1f} {(D - Dt) / dD:6.1f} "
          f"{(f'{phi:10.1f}' if p == 4 else '     n/a')}")

P("\nRanges")
for (lab, p), x in sorted(res.items()):
    red, phi, nu = zip(*x)
    s = f"  to {lab:5s}, D_h^{p} ({'Kazoe [4, 5]' if p == 4 else 'Li [6]'}): D_h smaller by {min(red):.1f}-{max(red):.1f} %, {min(nu):.1f}-{max(nu):.1f} times the stated D_h uncertainty"
    if p == 4:
        s += f"; blocked fraction {min(phi):.1f}-{max(phi):.1f} %"
    P(s)
m394 = 2.45
P(f"\n394 nm square of [4] with the value of its figures ({m394}) instead of the table: to bulk D_h smaller by {100 * (1 - (1 / m394) ** 0.25):.1f} %, "
  f"blocked {100 * (1 - 1 / m394):.1f} %; to the bound {100 * (1 - (BOUND / m394) ** 0.25):.1f} %, blocked {100 * (1 - BOUND / m394):.1f} %")
P("Stated by the sources: [4] about 99 % of the channels unbroken (p. 283), i.e. 1 % blocked changes the value by 1.01 %; [6] excluded channels with bubbles (p. 2450).")

with open(os.path.join(HERE, "measurement_error_to_bound_output.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
