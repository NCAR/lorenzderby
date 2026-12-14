#!/usr/bin/env python
"""
Does Levenberg-Marquardt work on the Gjini et al. (2026) test problems once its
finite-difference Jacobian uses a wide step?

In the paper LM (scipy.optimize.least_squares, method="lm", default step) stops
at its starting guess: a step of ~1e-8 differentiates the chaotic noise of the
forward model, not the large-scale shape of the loss. Here the same solver and
the authors' residual function are used, with the Jacobian step widened:

  * "relative": the solver's own diff_step argument. For method="lm" the step
    for coordinate j is diff_step * |x_j|, so it is narrow wherever x_j is small;
  * "forward" / "central": a Jacobian supplied to the solver, built from forward
    or central differences with the same absolute step h in every (whitened)
    coordinate. Costs n or 2n forward runs per Jacobian for n unknowns.

Problems: "const" = one unknown forcing (paper Fig. 5), "grid" = 40 unknown
grid-point forcings (paper Fig. 6). Start: one prior draw, as in the paper.

Cost and stopping: every forward run LM makes is counted (residual and Jacobian
evaluations). Each residual evaluation at a trial point also gives that point's
RMSE (Eq. 36), so the cost to reach a target is the number of runs spent up to
the first trial point whose RMSE is below it; no extra check runs are needed.

The figure compares LM at its best step with the ensemble methods and the
SGD-style optimizers, read from the caches of replicate_fig5_sgd.py and
replicate_fig6_sgd.py (run those first). Those methods do not count the one run
per iteration that checks the RMSE; LM's count includes everything.

Usage:
    python lm_wide_step.py            # run what is not cached yet, print the table, plot
    python lm_wide_step.py --replot   # table and figure from the cache
    python lm_wide_step.py --no-plot  # runs and table only
"""
import argparse
import csv
import multiprocessing as mp
import os
import pickle
import time
import warnings
from types import SimpleNamespace

import numpy as np
from scipy.optimize import least_squares

import replicate_fig5_sgd as f5
import replicate_fig6_sgd as f6

PROBLEMS = {
    "const": SimpleNamespace(
        label="1 unknown (Fig. 5)", n=1, r=f5.gl96.r, args=f5.ARGS, Y=f5.Y,
        Rsi=f5.R_SQRT_INV, MU=f5.MU, Bs=f5.B_SQRT, truth=np.array([f5.PHI_TRUE]),
        max_nfev=f5.MAX_ITER, to_phi=lambda v: f5.B_SQRT * v + f5.MU),
    "grid": SimpleNamespace(
        label="40 unknowns (Fig. 6)", n=f6.NX, r=f6.ml96.r, args=f6.ARGS, Y=f6.Y,
        Rsi=f6.R_SQRT_INV, MU=f6.MU, Bs=f6.B_SQRT, truth=f6.PHI_TRUE,
        max_nfev=f6.MAX_ITER, to_phi=f6.to_phi),
}
TARGETS = (1.0, 1.1, 1.2)
N_EXP = 100
# (mode, step). The first entry reproduces the paper's LM baseline.
H_SWEEP = (0.03, 0.1, 0.3, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0)   # absolute steps, whitened units
CONFIGS = [("relative", None), ("relative", 0.3), ("relative", 1.0)]
CONFIGS += [("forward", h) for h in H_SWEEP] + [("central", 1.0), ("central", 4.0)]
RELIABLE = 0.9                                  # as in replicate_fig6_sgd.py

RESULTS = f5.HERE / "results"
FIGURE = f5.HERE / "lm_wide_step.png"


class Counted:
    """The authors' residual function with a run counter and an RMSE log."""

    def __init__(self, P):
        self.P, self.runs, self.trace, self.last = P, 0, [], (None, None)

    def _r(self, v):
        self.runs += 1
        return self.P.r(v, *self.P.args, self.P.Y, self.P.Rsi, self.P.MU, self.P.Bs)

    def residual(self, v):
        r = self._r(v)
        n_y = len(self.P.Y)
        self.trace.append((self.runs, np.sqrt(2) * np.linalg.norm(r[:n_y]) / np.sqrt(n_y),
                           np.array(v, float)))
        self.last = (np.array(v, float), r)
        return r

    def jac(self, v, mode, h):
        J = np.empty((len(self.P.Y) + self.P.n, self.P.n))
        if mode == "forward":       # reuse the residual LM just computed at v
            r0 = self.last[1] if np.array_equal(v, self.last[0]) else self._r(v)
        for j in range(self.P.n):
            e = np.zeros(self.P.n)
            e[j] = h
            J[:, j] = ((self._r(v + e) - r0) / h if mode == "forward"
                       else (self._r(v + e) - self._r(v - e)) / (2 * h))
        return J


def lm_task(task):
    prob, mode, h, seed = task
    P = PROBLEMS[prob]
    np.random.seed(seed)
    v0 = np.random.normal(0, 1, size=P.n)          # same start as the paper's LM runs
    c = Counted(P)
    kw = dict(method="lm", xtol=1e-8, ftol=1e-8, max_nfev=P.max_nfev)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            if mode == "relative":
                # The solver differences internally; count its Jacobian runs via nfev.
                sol = least_squares(c.residual, v0, diff_step=h, **kw)
            else:
                sol = least_squares(c.residual, v0, jac=lambda v: c.jac(v, mode, h), **kw)
            v_end = sol.x
        except (ValueError, np.linalg.LinAlgError):
            v_end = np.full(P.n, np.nan)
    runs, rm, vs = (np.array([t[i] for t in c.trace]) for i in range(2)), None, None
    runs, rm = runs
    out = dict(total_runs=c.runs, hit={})
    if mode == "relative":
        # Trial points and Jacobian perturbations share one call log here; only
        # the solver's final point is a clean estimate, so check it directly.
        fin = np.isfinite(v_end).all()
        final_rmse = (np.sqrt(2) * np.linalg.norm(c._r(v_end)[:len(P.Y)]) / np.sqrt(len(P.Y))
                      if fin else np.nan)
        for t in TARGETS:
            if fin and final_rmse < t:
                out["hit"][t] = (c.runs, P.to_phi(v_end))
    else:
        for t in TARGETS:
            k = np.nonzero(rm < t)[0]
            if len(k):
                out["hit"][t] = (int(runs[k[0]]), P.to_phi(c.trace[k[0]][2]))
        final_rmse = rm[-1] if len(rm) else np.nan
    out.update(final_rmse=float(final_rmse), phi_end=P.to_phi(v_end),
               moved=float(np.linalg.norm(v_end - v0) / np.linalg.norm(v0)))
    return task, out


def run_all(res, cache, n_proc):
    jobs = [(p, m, h, s) for p in PROBLEMS for m, h in CONFIGS for s in range(N_EXP)]
    jobs = [j for j in jobs if j not in res]
    if jobs:
        print(f"Running {len(jobs)} LM runs on {n_proc} processes ...", flush=True)
        t0 = time.time()
        with mp.Pool(n_proc) as pool:
            for i, (key, val) in enumerate(pool.imap_unordered(lm_task, jobs, 4), 1):
                res[key] = val
                if i % 500 == 0 or i == len(jobs):
                    print(f"  {i}/{len(jobs)} done ({(time.time() - t0) / 60:.1f} min)",
                          flush=True)
        cache.write_bytes(pickle.dumps(res))
    return res


def summarise(res, prob, mode, h, target):
    P = PROBLEMS[prob]
    runs = [res[(prob, mode, h, s)] for s in range(N_EXP)]
    ok = np.array([target in r["hit"] for r in runs])
    cost = np.array([r["hit"][target][0] if target in r["hit"] else r["total_runs"]
                     for r in runs], float)
    phi = np.array([r["hit"][target][1] if target in r["hit"] else r["phi_end"]
                    for r in runs])
    err = np.sqrt(np.mean((phi - P.truth) ** 2, axis=-1))
    return dict(ok=ok, runs=cost, err=err,
                final_rmse=np.array([r["final_rmse"] for r in runs]),
                moved=np.array([r["moved"] for r in runs]))


def write_table(res):
    rows = [("problem", "jacobian", "step", "target_rmse", "success_pct",
             "mean_runs", "p05_runs", "p95_runs", "mean_runs_when_reached",
             "median_final_rmse", "median_rms_err")]
    for prob in PROBLEMS:
        for mode, h in CONFIGS:
            for t in TARGETS:
                d = summarise(res, prob, mode, h, t)
                rows.append((prob, mode, "default" if h is None else f"{h:g}", t,
                             f"{100 * d['ok'].mean():.0f}", f"{d['runs'].mean():.0f}",
                             f"{np.percentile(d['runs'], 5):.0f}",
                             f"{np.percentile(d['runs'], 95):.0f}",
                             f"{d['runs'][d['ok']].mean():.0f}" if d["ok"].any() else "-",
                             f"{np.nanmedian(d['final_rmse']):.2f}",
                             f"{np.nanmedian(d['err']):.2f}"))
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "lm_wide_step.csv", "w", newline="") as fh:
        csv.writer(fh).writerows(rows)
    width = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]
    for r in rows:
        if r[3] in ("target_rmse", 1.0, 1.2):
            print("  ".join(str(c).ljust(w) for c, w in zip(r, width)))
    print(f"(all targets: {RESULTS / 'lm_wide_step.csv'})")


def best_forward(res, prob, target):
    """Step of the forward-difference Jacobian chosen by the tuning rule of
    replicate_fig6_sgd.py: reliable first, then fewest runs."""
    cands = [(h, summarise(res, prob, "forward", h, target)) for h in H_SWEEP]
    return min(cands, key=lambda c: (c[1]["ok"].mean() < RELIABLE,
                                     -min(c[1]["ok"].mean(), RELIABLE),
                                     c[1]["runs"].mean()))


def make_figure(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    C, INK, MUTED, GRID = f5.COLORS, f5.INK, f5.MUTED, f5.GRID
    plt.rcParams.update({
        "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "legend.frameon": False})
    # Ensemble and SGD-style results from the two replication scripts' caches.
    r5 = pickle.loads((RESULTS / "raw_runs.pkl").read_bytes())
    r6 = pickle.loads((RESULTS / "fig6_raw_runs.pkl").read_bytes())
    others = {
        "const": {**f5.summarise_eki(r5), **f5.summarise_grad(r5, f5.H_MAIN)},
        "grid": {**f6.summarise_eki(r6, N_EXP),
                 **f6.summarise_grad(r6, N_EXP, f6.GRAD_METHODS, f6.K_GRID)}}
    methods = (*f5.EKI_METHODS, *f5.GRAD_METHODS)

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), width_ratios=[1, 1.25])
    fig.subplots_adjust(left=0.07, right=0.985, top=0.82, bottom=0.1, hspace=0.55,
                        wspace=0.17)
    for row, prob in enumerate(PROBLEMS):
        P = PROBLEMS[prob]
        # ---- success against the Jacobian step ----
        ax = axes[row, 0]
        xs = np.arange(len(H_SWEEP))
        for t, ls, mk in ((1.2, (0, (5, 1.5)), "s"), (1.0, "-", "o")):
            rate = [100 * summarise(res, prob, "forward", h, t)["ok"].mean() for h in H_SWEEP]
            base = 100 * summarise(res, prob, "relative", None, t)["ok"].mean()
            ax.plot(xs, rate, color=C["LM"], lw=2, ls=ls, marker=mk, ms=6.5,
                    markeredgecolor="white", markeredgewidth=1, label=f"target RMSE {t:g}")
            ax.plot([-1.4], [base], color=C["LM"], ls="none", marker=mk, ms=6.5,
                    markeredgecolor="white", markeredgewidth=1)
        ax.axvline(-0.7, color=GRID, lw=1)
        ax.set_xticks([-1.4, *xs], ["default\n(paper)", *[f"{h:g}" for h in H_SWEEP]])
        ax.set_xlim(-2.0, xs[-1] + 0.4)
        ax.set_ylim(-4, 105)
        ax.set_ylabel("Experiments reaching target (%)")
        ax.set_xlabel("LM Jacobian step $h$ (forward differences, whitened units)")
        if row == 0:
            ax.legend(loc="lower right", bbox_to_anchor=(0.99, 0.06), fontsize=9,
                      handlelength=2.6)
        ax.text(0, 1.04, f"{P.label}: does LM reach the target?", transform=ax.transAxes,
                fontsize=10.5, fontweight="bold", va="bottom")
        # ---- cost against the other methods ----
        ax = axes[row, 1]
        names = (*methods, "LM")
        step = 0.092
        offs = (np.arange(len(names)) - (len(names) - 1) / 2) * step
        ticks = []
        for g, t in enumerate(TARGETS):
            h_best, d_lm = best_forward(res, prob, t)
            ticks.append(f"{t:g}\nLM: $h$ = {h_best:g}, reaches {100 * d_lm['ok'].mean():.0f}%")
            for j, m in enumerate(names):
                d = d_lm if m == "LM" else others[prob][(m, t)]
                lo, hi = np.percentile(d["runs"], [5, 95])
                x = g + offs[j]
                ax.plot([x, x], [lo, hi], color=C[m], lw=1.6, solid_capstyle="round",
                        zorder=2)
                ax.scatter(x, d["runs"].mean(), s=62 if m == "LM" else 44, zorder=3,
                           marker="X" if m == "LM" else ("D" if m in f5.GRAD_METHODS else "o"),
                           color=C[m], edgecolor="white", linewidth=1)
        ax.set_yscale("log")
        ax.set_xticks(range(len(TARGETS)), ticks)
        ax.tick_params(axis="x", labelsize=9)
        ax.set_xlim(-0.55, len(TARGETS) - 0.45)
        ax.set_xlabel("Target RMSE")
        ax.set_ylabel("Forward model runs")
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", length=0)
        ax.text(0, 1.04, f"{P.label}: cost to reach the target", transform=ax.transAxes,
                fontsize=10.5, fontweight="bold", va="bottom")
    handles = [Line2D([], [], ls="none", ms=7, color=C[m], markeredgecolor="white",
                      marker="D" if m in f5.GRAD_METHODS else "o", label=m) for m in methods]
    handles.append(Line2D([], [], ls="none", ms=9, marker="X", color=C["LM"],
                          markeredgecolor="white", label="LM, wide step"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), fontsize=9.5,
               bbox_to_anchor=(0.5, 0.915), columnspacing=1.4, handletextpad=0.3)
    fig.suptitle("Levenberg-Marquardt with a wide finite-difference Jacobian step on the "
                 "Gjini et al. (2026) Lorenz-96 problems", fontsize=12.5, fontweight="bold",
                 y=0.985)
    fig.text(0.5, 0.955, f"{N_EXP} experiments each. Right: mean and 5th–95th percentile of "
             "forward runs; LM at its best step, other methods at their tuned settings; "
             "experiments that miss the target count their full cost.\nLM's count includes "
             "every run it makes; the other methods exclude one RMSE-check run per "
             "iteration, as in the paper.",
             ha="center", va="top", fontsize=8.5, color=MUTED, linespacing=1.4)
    fig.savefig(FIGURE, dpi=170, facecolor="white")
    print(f"Figure written to {FIGURE}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--replot", action="store_true")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    cache = RESULTS / "lm_wide_step_runs.pkl"
    res = pickle.loads(cache.read_bytes()) if cache.exists() else {}
    if not a.replot:
        res = run_all(res, cache, a.procs)
    write_table(res)
    if not a.no_plot:
        make_figure(res)


if __name__ == "__main__":
    main()
