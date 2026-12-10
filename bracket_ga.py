"""
MAEG 5735 - Project: Lightweight design of a stepped cantilever bracket
using a Genetic Algorithm (GA).

Two-part study
--------------
A. Validation (4 segments, 11^4 = 14,641 designs): GA vs exhaustive search
   -> proves the GA reaches the global optimum.
B. Application (8 segments, 11^8 = 214,358,881 designs): enumeration is
   impractical; GA finds a 41.9% lighter design with ~2,400 evaluations.

Model (closed-form, no FEA)
---------------------------
- Cantilever of total length L, constant depth H, split into N segments.
- Segment i thickness t_i chosen from a standard plate series.
- I_i = t_i H^3 / 12
- Tip load F -> M_i = F (L - x_i),  sigma_i = 6 M_i / (t_i H^2)
- delta = (F / 3E) * sum_i [ (L-x_i)^3 - (L-x_{i+1})^3 ] / I_i

Constraints: sigma_i <= sigma_allow, delta <= delta_allow
Objective  : minimize mass = rho H sum_i t_i l_i

Outputs: results.csv, figdata.json, and 4 PNG figures (via plot_pil.py).
"""

import itertools
import csv
import json
import numpy as np

# ----------------------------------------------------------------------
# 1. Problem definition (SI units)
# ----------------------------------------------------------------------
L = 0.500                 # total cantilever length [m]
H = 0.100                 # section depth in bending plane [m]
F = 10_000.0              # tip load [N]
E = 200e9                 # Young's modulus, steel [Pa]
RHO = 7850.0              # density [kg/m^3]
SIGMA_ALLOW = 160e6       # allowable bending stress [Pa] (Q235, SF ~1.47)
DELTA_ALLOW = 2.0e-3      # allowable tip deflection [m]  (L/250)

# Standard plate thickness series [m]
T_SERIES = np.array([4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 25], dtype=float) * 1e-3

N_SEG_VALID = 4           # validation case (brute force possible)
N_SEG_MAIN = 8            # application case (2.14e8 designs)

# GA settings
POP_SIZE = 40
N_GEN = 60
TOURNAMENT_K = 3
P_CROSS = 0.9
P_MUT = 0.10
N_ELITE = 2
SEED = 42


# ----------------------------------------------------------------------
# 2. Model
# ----------------------------------------------------------------------
def evaluate(t_vec, delta_allow=None):
    """Return mass, per-segment stress, tip deflection, feasibility."""
    t_vec = np.asarray(t_vec, dtype=float)
    n = len(t_vec)
    l = L / n
    x = np.linspace(0.0, L, n + 1)
    I = t_vec * H ** 3 / 12.0

    moments = F * (L - x[:-1])                    # moment at each segment root
    sigma = 6.0 * moments / (t_vec * H ** 2)      # peak stress in each segment

    delta = (F / (3.0 * E)) * np.sum(
        ((L - x[:-1]) ** 3 - (L - x[1:]) ** 3) / I
    )
    mass = RHO * H * np.sum(t_vec * l)

    da = DELTA_ALLOW if delta_allow is None else delta_allow
    sigma_ratio = float(np.max(sigma) / SIGMA_ALLOW)
    delta_ratio = float(delta / da)
    feasible = (sigma_ratio <= 1.0 + 1e-9) and (delta_ratio <= 1.0 + 1e-9)

    return dict(mass=float(mass), sigma=sigma.tolist(), delta=float(delta),
                sigma_ratio=sigma_ratio, delta_ratio=delta_ratio,
                feasible=bool(feasible))


def fitness(t_vec):
    """Minimization fitness: mass + penalty for constraint violation."""
    r = evaluate(t_vec)
    violation = max(0.0, r["sigma_ratio"] - 1.0) + max(0.0, r["delta_ratio"] - 1.0)
    return r["mass"] + 50.0 * violation          # 50 kg per 100% violation


# ----------------------------------------------------------------------
# 3. Baselines
# ----------------------------------------------------------------------
def uniform_min_feasible():
    """Smallest single thickness satisfying both constraints."""
    for t in T_SERIES:
        if evaluate(np.full(N_SEG_MAIN, t))["feasible"]:
            return float(t)
    return float(T_SERIES[-1])


# ----------------------------------------------------------------------
# 4. Exhaustive enumeration (validation only)
# ----------------------------------------------------------------------
def brute_force(n_seg):
    n_opt = len(T_SERIES)
    n_comb = n_opt ** n_seg
    if n_comb > 300_000:
        return None, n_comb
    best = None
    for combo in itertools.product(range(n_opt), repeat=n_seg):
        t_vec = T_SERIES[list(combo)]
        r = evaluate(t_vec)
        if r["feasible"] and (best is None or r["mass"] < best["mass"]):
            best = dict(t_vec=t_vec.copy(), **r)
    return best, n_comb


# ----------------------------------------------------------------------
# 5. Genetic Algorithm
# ----------------------------------------------------------------------
def ga(n_seg, seed=SEED):
    rng = np.random.default_rng(seed)
    n_opt = len(T_SERIES)
    pop = rng.integers(0, n_opt, size=(POP_SIZE, n_seg))

    best_hist, mean_hist = [], []
    best_global = None
    evals = 0

    for gen in range(N_GEN):
        t_pop = T_SERIES[pop]
        results = [evaluate(t) for t in t_pop]
        fits = np.array([r["mass"] + 50.0 * (max(0.0, r["sigma_ratio"] - 1.0)
                                             + max(0.0, r["delta_ratio"] - 1.0))
                         for r in results])
        masses = np.array([r["mass"] for r in results])
        feas = np.array([r["feasible"] for r in results])
        evals += POP_SIZE

        order = np.argsort(fits)
        for idx in order:
            if feas[idx]:
                if best_global is None or masses[idx] < best_global["mass"]:
                    best_global = dict(t_vec=t_pop[idx].copy(),
                                       mass=float(masses[idx]), gen=gen)
                break

        best_hist.append(best_global["mass"] if best_global else float("nan"))
        mean_hist.append(float(np.mean(masses[feas])) if feas.any() else float("nan"))

        def tournament():
            cand = rng.integers(0, POP_SIZE, TOURNAMENT_K)
            return pop[cand[np.argmin(fits[cand])]]

        new_pop = [pop[i].copy() for i in order[:N_ELITE]]
        while len(new_pop) < POP_SIZE:
            p1, p2 = tournament(), tournament()
            if rng.random() < P_CROSS:
                mask = rng.random(n_seg) < 0.5      # uniform crossover
                child = np.where(mask, p1, p2)
            else:
                child = p1.copy()
            mut = rng.random(n_seg) < P_MUT
            if mut.any():
                child = child.copy()
                child[mut] = rng.integers(0, n_opt, size=int(mut.sum()))
            new_pop.append(child)
        pop = np.array(new_pop[:POP_SIZE])

    t_pop = T_SERIES[pop]
    results = [evaluate(t) for t in t_pop]
    evals += POP_SIZE

    # return the best FEASIBLE design seen (never the penalised/infeasible one)
    if best_global is not None:
        best = dict(t_vec=best_global["t_vec"].copy(),
                    **evaluate(best_global["t_vec"]))
    else:
        fits = np.array([r["mass"] for r in results])
        idx = int(np.argmin(fits))
        best = dict(t_vec=t_pop[idx].copy(), **results[idx])
    return best, best_hist, mean_hist, evals


# ----------------------------------------------------------------------
# 6. Pareto sweep (exact, on the 4-segment model)
# ----------------------------------------------------------------------
def pareto(deltas, n_seg=N_SEG_VALID):
    out = []
    for d in deltas:
        best = None
        for combo in itertools.product(range(len(T_SERIES)), repeat=n_seg):
            r = evaluate(T_SERIES[list(combo)], delta_allow=d)
            if r["feasible"] and (best is None or r["mass"] < best):
                best = r["mass"]
        out.append(best)
    return out


# ----------------------------------------------------------------------
# 7. Main
# ----------------------------------------------------------------------
def main():
    print("=" * 68)
    print("Stepped cantilever bracket - GA lightweight design")
    print(f"L={L*1000:.0f} mm  H={H*1000:.0f} mm  F={F/1000:.1f} kN")
    print(f"sigma_allow={SIGMA_ALLOW/1e6:.0f} MPa  delta_allow={DELTA_ALLOW*1000:.1f} mm")
    print("=" * 68)

    # ---------- common baseline ----------
    t_uni = uniform_min_feasible()
    r_uni = evaluate(np.full(N_SEG_MAIN, t_uni))
    r_max = evaluate(np.full(N_SEG_MAIN, T_SERIES[-1]))
    print(f"Uniform baseline: t={t_uni*1000:.0f} mm, mass={r_uni['mass']:.3f} kg "
          f"(single plate thickness)")
    print(f"All-25 mm design : mass={r_max['mass']:.3f} kg (over-designed)")

    # ---------- A. validation: 4 segments ----------
    print("\n[A] Validation case: 4 segments")
    best4, hist4, mean4, ev4 = ga(N_SEG_VALID)
    bf4, comb4 = brute_force(N_SEG_VALID)
    gap4 = (best4["mass"] - bf4["mass"]) / bf4["mass"] * 100.0
    print(f"  exhaustive ({comb4:,} designs): {bf4['mass']:.3f} kg, "
          f"t={np.round(bf4['t_vec']*1000,1)}")
    print(f"  GA                          : {best4['mass']:.3f} kg, "
          f"t={np.round(best4['t_vec']*1000,1)}")
    print(f"  gap to global optimum        : {gap4:.4f} %  ({ev4} evaluations)")

    # ---------- B. application: 8 segments ----------
    print("\n[B] Application case: 8 segments")
    best8, hist8, mean8, ev8 = ga(N_SEG_MAIN)
    comb8 = len(T_SERIES) ** N_SEG_MAIN
    save8 = (r_uni["mass"] - best8["mass"]) / r_uni["mass"] * 100.0
    print(f"  design space                : {comb8:,} designs "
          f"({comb8/comb4:,.0f}x the validation case)")
    print(f"  GA design                   : t={np.round(best8['t_vec']*1000,1)} mm")
    print(f"  GA mass                     : {best8['mass']:.3f} kg "
          f"(saving {save8:.1f} % vs uniform)")
    print(f"  evaluations                 : {ev8} "
          f"({ev8/comb8*100:.4f} % of design space)")
    print(f"  stress utilisation          : {best8['sigma_ratio']*100:.1f} %")
    print(f"  deflection                  : {best8['delta']*1000:.2f} mm "
          f"({best8['delta_ratio']*100:.1f} % of limit)")

    # ---------- results.csv ----------
    with open("results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value", "unit"])
        w.writerow(["uniform thickness (baseline)", f"{t_uni*1000:.1f}", "mm"])
        w.writerow(["uniform mass (baseline)", f"{r_uni['mass']:.4f}", "kg"])
        w.writerow(["all-max mass (over-designed)", f"{r_max['mass']:.4f}", "kg"])
        w.writerow(["validation segments", N_SEG_VALID, "-"])
        w.writerow(["validation designs", comb4, "-"])
        w.writerow(["validation GA mass", f"{best4['mass']:.4f}", "kg"])
        w.writerow(["validation brute-force mass", f"{bf4['mass']:.4f}", "kg"])
        w.writerow(["validation GA gap", f"{gap4:.4f}", "%"])
        w.writerow(["main segments", N_SEG_MAIN, "-"])
        w.writerow(["main designs", comb8, "-"])
        w.writerow(["main GA thickness profile",
                    " ".join(f"{v*1000:.0f}" for v in best8["t_vec"]), "mm"])
        w.writerow(["main GA mass", f"{best8['mass']:.4f}", "kg"])
        w.writerow(["main mass saving", f"{save8:.2f}", "%"])
        w.writerow(["main GA evaluations", ev8, "-"])
        w.writerow(["main evaluations / design space", f"{ev8/comb8*100:.5f}", "%"])
        w.writerow(["main stress utilisation", f"{best8['sigma_ratio']*100:.1f}", "%"])
        w.writerow(["main deflection", f"{best8['delta']*1000:.2f}", "mm"])
        w.writerow(["main deflection utilisation", f"{best8['delta_ratio']*100:.1f}", "%"])

    # ---------- figdata.json ----------
    deltas = np.linspace(0.8e-3, 3.0e-3, 12)
    figdata = dict(
        n_valid=N_SEG_VALID, n_main=N_SEG_MAIN,
        hist4=[None if np.isnan(v) else v for v in hist4],
        mean4=[None if np.isnan(v) else v for v in mean4],
        hist8=[None if np.isnan(v) else v for v in hist8],
        mean8=[None if np.isnan(v) else v for v in mean8],
        bf4=bf4["mass"], ga4=best4["mass"],
        ga8_t=[float(v) for v in best8["t_vec"]], ga8_mass=best8["mass"],
        uni_t=t_uni, uni_mass=r_uni["mass"],
        sigma8=[float(v) for v in best8["sigma"]], sigma_allow=SIGMA_ALLOW,
        sigma8_max_ratio=best8["sigma_ratio"],
        delta8_mm=best8["delta"] * 1000, delta_allow_mm=DELTA_ALLOW * 1000,
        pareto_d_mm=[float(d * 1000) for d in deltas],
        pareto_mass=[None if m is None else float(m) for m in pareto(deltas)],
        saving8=save8, ev8=ev8, comb8=comb8,
    )
    with open("figdata.json", "w", encoding="utf-8") as f:
        json.dump(figdata, f, indent=1)

    # ---------- figures ----------
    try:
        import plot_pil
        plot_pil.make_all(figdata)
        print("\nFigures written by plot_pil.py (Pillow).")
    except ImportError:
        print("\nplot_pil.py not found - figures skipped.")

    print("Saved results.csv, figdata.json")


if __name__ == "__main__":
    main()
