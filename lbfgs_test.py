#!/usr/bin/env python
"""
L-BFGS on the Gjini et al. (2026) Lorenz-96 problems.

L-BFGS builds a curvature model from differences of successive gradients, so it
is sensitive to gradient noise in a way SGD is not. Two implementations are
tried, each with the gradient estimators used in the earlier scripts.

Implementations
  "scipy"  scipy.optimize.minimize(method="L-BFGS-B"): the standard algorithm
           with its Wolfe line search. Every line-search trial needs the loss
           and the gradient.
  "fixed"  L-BFGS with a fixed step length lr and no line search, as
           torch.optim.LBFGS does by default: two-loop recursion over the last
           10 curvature pairs, a pair is kept only if y.s > 1e-10, the initial
           Hessian scale is y.s / y.y, and the first step is scaled by
           min(1, 1/|g|_1).

Gradients of L(v) = 0.5 |R^-1/2 (G - y)|^2 + 0.5 |v|^2
  "fd"        central differences of the scalar loss in every coordinate with
              step h (2n runs for n unknowns);
  "random"    central differences along k random sign vectors, as in
              replicate_fig6_sgd.py (2k runs; 40 unknowns only);
  "jacobian"  g = J^T r(v) with the Jacobian J of the residual estimated once
              at the start by forward differences with a wide step h (n runs)
              and then frozen, as in precond_sgd.py (1 run per gradient).

Start: one prior draw, as for LM and the SGD-style optimizers. Every forward
run is counted. One run at each iterate (each line-search trial for "scipy")
gives the loss and the RMSE (Eq. 36); the cost to reach a target is the number
of runs spent up to the first such point whose RMSE is below it. An experiment
ends at the paper's iteration cap (100 / 150) or, for 40 unknowns, after 6000
runs, the largest budget the SGD-style optimizers had. The tuning rule is that
of replicate_fig6_sgd.py.

The figure ranks every method tested so far at target RMSE 1, read from the
caches of the earlier scripts (run those first).

Usage:
    python lbfgs_test.py            # run what is not cached yet, table, figure
    python lbfgs_test.py --replot   # table and figure from the cache
    python lbfgs_test.py --no-plot  # runs and table only
"""
import argparse
import csv
import multiprocessing as mp
import os
import pickle
import random
import time
import warnings

import numpy as np
from scipy.optimize import minimize

import emulator_opt as eo
import lm_wide_step as lw
import precond_sgd as ps
import replicate_fig5_sgd as f5
import replicate_fig6_sgd as f6

PROBLEMS, TARGETS, N_EXP, RELIABLE = lw.PROBLEMS, lw.TARGETS, lw.N_EXP, lw.RELIABLE
HISTORY = 10
V_BOUND = 50.0
RUN_CAP = {"const": 10 ** 9, "grid": 6000}
VARIANTS = [(i, g) for i in ("scipy", "fixed") for g in ("fd", "random", "jacobian")]
IMPL = {"scipy": "L-BFGS-B (line search)", "fixed": "L-BFGS (fixed step)"}
GRAD = {"fd": "FD gradient", "random": "random-dir. gradient", "jacobian": "Jacobian gradient"}
SHORT = {"Precond. SGD, whitened random directions": "Precond. SGD, whitened random dirs.",
         "Precond. SGD, random directions": "Precond. SGD, random dirs.",
         "Emulator: symmetry-aware quadratic": "Emulator: symmetry-aware"}

# Settings tried, per problem: (implementation, gradient, h, lr, k)
_g1 = [("fd", h, 0) for h in (0.125, 0.5, 1.0)] + [("jacobian", h, 0) for h in (2.0, 8.0)]
_g40 = ([("fd", h, 0) for h in (0.3, 1.0)] + [("random", 0.3, 20)]
        + [("jacobian", h, 0) for h in (6.0, 12.0)])
CONFIGS = {
    "const": [("scipy", g, h, None, k) for g, h, k in _g1]
             + [("fixed", g, h, lr, k) for g, h, k in _g1 for lr in (0.3, 0.5, 1.0)],
    "grid": [("scipy", g, h, None, k) for g, h, k in _g40]
            + [("fixed", g, h, lr, k) for g, h, k in _g40 for lr in (0.1, 0.3, 0.5, 1.0)],
}

RESULTS = f5.HERE / "results"
CACHE = RESULTS / "lbfgs_runs.pkl"
FIGURE = f5.HERE / "lbfgs_test.png"


class Done(Exception):
    pass


def two_loop(g, S, Y, gamma):
    """L-BFGS direction -H g from the stored pairs (oldest first)."""
    q, alphas = g.copy(), []
    for s, y in zip(reversed(S), reversed(Y)):
        a = (s @ q) / (y @ s)
        alphas.append(a)
        q -= a * y
    q *= gamma
    for (s, y), a in zip(zip(S, Y), reversed(alphas)):
        q += (a - (y @ q) / (y @ s)) * s
    return -q


def lbfgs_fixed(loss_grad, v, lr, max_iter):
    """Fixed-step L-BFGS; loss_grad(v) returns (loss, gradient) and may raise Done."""
    S, Y, gamma, v_prev, g_prev = [], [], 1.0, None, None
    for it in range(max_iter):
        _, g = loss_grad(v)
        if it:
            s, y = v - v_prev, g - g_prev
            if y @ s > 1e-10:
                S, Y = (S + [s])[-HISTORY:], (Y + [y])[-HISTORY:]
                gamma = (y @ s) / (y @ y)
        d = two_loop(g, S, Y, gamma) if it else -g
        t = lr * min(1.0, 1.0 / np.abs(g).sum()) if it == 0 else lr
        v_prev, g_prev, v = v, g, v + t * d
        if not np.all(np.isfinite(v)) or np.abs(v).max() > V_BOUND:
            raise Done("diverged")
    return v


def lbfgs_task(task):
    prob, impl, grad, h, lr, k, seed = task
    P = PROBLEMS[prob]
    np.random.seed(seed)
    v0 = np.random.normal(0, 1, size=P.n)
    c = lw.Counted(P)
    sq2, cap = np.sqrt(2), RUN_CAP[prob]
    J = None

    def loss(x):
        r = c._r(x)
        return r @ r

    def loss_grad(v):
        nonlocal J
        if c.runs >= cap or (c.trace and c.trace[-1][1] < TARGETS[0]):
            raise Done("budget" if c.runs >= cap else "target")
        r = sq2 * c.residual(v)                       # one run: loss and RMSE of this point
        if grad == "jacobian":
            if J is None:
                J = sq2 * c.jac(v, "forward", h)      # n runs, once
            g = J.T @ r
        elif grad == "fd":
            g = np.empty(P.n)
            for j in range(P.n):
                e = np.zeros(P.n)
                e[j] = h
                g[j] = (loss(v + e) - loss(v - e)) / (2 * h)
        else:
            g = np.zeros(P.n)
            for _ in range(k):
                d = np.random.choice((-1.0, 1.0), size=P.n)
                g += (loss(v + h * d) - loss(v - h * d)) / (2 * h) * d
            g /= k
        return 0.5 * r @ r, g

    end = "finished"
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            if impl == "scipy":
                sol = minimize(loss_grad, v0, jac=True, method="L-BFGS-B",
                               options=dict(maxiter=P.max_nfev, maxfun=10 ** 7, maxcor=HISTORY))
                end = "solver stopped" if sol.nit < P.max_nfev else "iteration cap"
            else:
                lbfgs_fixed(loss_grad, v0, lr, P.max_nfev)
                end = "iteration cap"
        except Done as e:
            end = str(e)
    runs = np.array([t[0] for t in c.trace])
    rmse = np.array([t[1] for t in c.trace])
    hit = {}
    for t in TARGETS:
        i = np.nonzero(rmse < t)[0]
        if len(i):
            hit[t] = (int(runs[i[0]]), P.to_phi(c.trace[i[0]][2]))
    return task, dict(hit=hit, total_runs=c.runs, end=end, rmse=rmse, runs_at=runs,
                      phi_end=P.to_phi(c.trace[-1][2]))


def run_all(res, n_proc):
    jobs = [(p, *cfg, s) for p in PROBLEMS for cfg in CONFIGS[p] for s in range(N_EXP)]
    jobs = [j for j in jobs if j not in res]
    random.Random(0).shuffle(jobs)
    if jobs:
        print(f"Running {len(jobs)} L-BFGS experiments on {n_proc} processes ...", flush=True)
        t0, last = time.time(), time.time()
        with mp.Pool(n_proc) as pool:
            for i, (key, val) in enumerate(pool.imap_unordered(lbfgs_task, jobs, 2), 1):
                res[key] = val
                if i % 500 == 0 or i == len(jobs):
                    print(f"  {i}/{len(jobs)} done ({(time.time() - t0) / 60:.1f} min)",
                          flush=True)
                if time.time() - last > 300:
                    CACHE.write_bytes(pickle.dumps(res))
                    last = time.time()
        CACHE.write_bytes(pickle.dumps(res))
    return res


def summarise(res, prob, cfg, target):
    P = PROBLEMS[prob]
    runs = [res[(prob, *cfg, s)] for s in range(N_EXP)]
    ok = np.array([target in r["hit"] for r in runs])
    cost = np.array([r["hit"][target][0] if target in r["hit"] else r["total_runs"]
                     for r in runs], float)
    phi = np.array([r["hit"][target][1] if target in r["hit"] else r["phi_end"] for r in runs])
    ends = [r["end"] for r in runs]
    return dict(cfg=cfg, ok=ok, runs=cost,
                err=np.sqrt(np.mean((phi - P.truth) ** 2, axis=-1)),
                final=np.array([np.median(r["rmse"][-3:]) for r in runs]),
                ends={e: ends.count(e) for e in sorted(set(ends))})


def _rank(d):
    ok = d["ok"].mean()
    return (ok < RELIABLE, -min(ok, RELIABLE), d["runs"].mean())


def best(res, prob, impl, grad, target):
    cands = [summarise(res, prob, cfg, target) for cfg in CONFIGS[prob]
             if cfg[0] == impl and cfg[1] == grad]
    return min(cands, key=_rank) if cands else None


def _setting(cfg):
    _, grad, h, lr, k = cfg
    return (f"h={h:g}" + (f" k={k}" if grad == "random" else "")
            + ("" if lr is None else f" lr={lr:g}"))


def write_table(res):
    head = ("problem", "implementation", "gradient", "target_rmse", "tuned_setting",
            "success_pct", "mean_runs", "p05_runs", "p95_runs", "median_final_rmse",
            "median_rms_err", "how_runs_ended")

    def row(prob, d, t):
        return (prob, d["cfg"][0], d["cfg"][1], t, _setting(d["cfg"]),
                f"{100 * d['ok'].mean():.0f}", f"{d['runs'].mean():.0f}",
                f"{np.percentile(d['runs'], 5):.0f}", f"{np.percentile(d['runs'], 95):.0f}",
                f"{np.nanmedian(d['final']):.2f}", f"{np.nanmedian(d['err']):.2f}",
                "; ".join(f"{k} {v}" for k, v in d["ends"].items()))

    rows, full = [head], [head]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for prob in PROBLEMS:
            for impl, grad in VARIANTS:
                for t in TARGETS:
                    d = best(res, prob, impl, grad, t)
                    if d is not None:
                        rows.append(row(prob, d, t))
            for cfg in CONFIGS[prob]:
                full += [row(prob, summarise(res, prob, cfg, t), t) for t in TARGETS]
    RESULTS.mkdir(exist_ok=True)
    for name, table in (("lbfgs_summary.csv", rows), ("lbfgs_all_settings.csv", full)):
        with open(RESULTS / name, "w", newline="") as fh:
            csv.writer(fh).writerows(table)
    width = [max(len(str(r[i])) for r in rows) for i in range(len(head))]
    for r in rows:
        if r[3] in ("target_rmse", 1.0, 1.2):
            print("  ".join(str(c).ljust(w) for c, w in zip(r, width)))
    print(f"(every setting: {RESULTS / 'lbfgs_all_settings.csv'})")


def make_figure(res, target=1.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C, INK, MUTED, GRID = f5.COLORS, f5.INK, f5.MUTED, f5.GRID
    plt.rcParams.update({
        "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True})
    r5 = pickle.loads((RESULTS / "raw_runs.pkl").read_bytes())
    r6 = pickle.loads((RESULTS / "fig6_raw_runs.pkl").read_bytes())
    rlm = pickle.loads((RESULTS / "lm_wide_step_runs.pkl").read_bytes())
    rps = pickle.loads(ps.CACHE.read_bytes())
    rem = pickle.loads(eo.CACHE.read_bytes())
    others = {
        "const": {**f5.summarise_eki(r5), **f5.summarise_grad(r5, f5.H_MAIN)},
        "grid": {**f6.summarise_eki(r6, N_EXP),
                 **f6.summarise_grad(r6, N_EXP, f6.GRAD_METHODS, f6.K_GRID)}}

    fig, axes = plt.subplots(1, 2, figsize=(16, 7.9))
    fig.subplots_adjust(left=0.205, right=0.955, top=0.82, bottom=0.08, wspace=0.98)
    for ax, prob in zip(axes, PROBLEMS):
        P = PROBLEMS[prob]
        rows = [(m, others[prob][(m, target)], C[m], False)
                for m in (*f5.EKI_METHODS, *f5.GRAD_METHODS)]
        rows.append(("LM, wide step", lw.best_forward(rlm, prob, target)[1], C["LM"], False))
        for v in ps.VARIANTS:
            rows.append((ps.LABELS[v], ps.best(rps, prob, v, target), INK, False))
        for e in eo.EMULATORS:
            d = eo.best(rem, prob, e, target)
            if d is not None:
                rows.append((eo.LABELS[e], d, INK, False))
        for impl, grad in VARIANTS:
            d = best(res, prob, impl, grad, target)
            if d is not None:
                rows.append((f"{IMPL[impl]}, {GRAD[grad]}", d, INK, True))
        rows.sort(key=lambda r: (_rank(r[1])[0], r[1]["runs"].mean()))
        ys = np.arange(len(rows))[::-1]
        n_rel = sum(r[1]["ok"].mean() >= RELIABLE for r in rows)
        for y, (label, d, col, new) in zip(ys, rows):
            rel = d["ok"].mean() >= RELIABLE
            lo, hi = np.percentile(d["runs"], [5, 95])
            if new:
                ax.axhspan(y - 0.5, y + 0.5, color="#f1f1f1", zorder=0, lw=0)
            ax.plot([lo, hi], [y, y], color=col, lw=1.8, solid_capstyle="round", zorder=2)
            ax.scatter(d["runs"].mean(), y, s=70 if new else 48, zorder=3,
                       marker="s" if new else "o",
                       facecolor=col if rel else "white", edgecolor="white" if rel else col,
                       linewidth=1 if rel else 1.6)
            ax.text(1.02, y, f"{100 * d['ok'].mean():.0f}%", transform=ax.get_yaxis_transform(),
                    va="center", ha="left", fontsize=9, color=INK)
        ax.axhline(len(rows) - n_rel - 0.5, color=MUTED, lw=0.8, ls=(0, (4, 3)))
        ax.set_yticks(ys, [SHORT.get(r[0], r[0]) for r in rows], fontsize=9.5)
        for tick, r in zip(ax.get_yticklabels(), rows):
            tick.set_color(INK)
            tick.set_fontweight("bold" if r[3] else "normal")
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_xscale("log")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel(f"Forward model runs to RMSE {target:g}")
        ax.text(1.02, len(rows) - 0.25, "reached", transform=ax.get_yaxis_transform(),
                va="bottom", ha="left", fontsize=8.5, color=MUTED)
        ax.set_title(P.label, fontsize=11, fontweight="bold", loc="left", pad=18)
    fig.suptitle(f"Every method tested, ranked by cost to reach RMSE {target:g}: "
                 "Gjini et al. (2026) Lorenz-96 problems", fontsize=12.5, fontweight="bold",
                 y=0.985)
    fig.text(0.5, 0.945, f"{N_EXP} experiments each, every method at its tuned setting. Marker: "
             "mean; bar: 5th–95th percentile; experiments that miss the target count their full "
             "cost. L-BFGS rows are shaded.\nFilled marker: reaches the target in at least "
             f"{100 * RELIABLE:.0f}% of experiments (above the dashed line); open: fewer. "
             "Ensemble and plain SGD-style counts exclude one RMSE-check run per iteration, "
             "as in the paper.",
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
    res = pickle.loads(CACHE.read_bytes()) if CACHE.exists() else {}
    if not a.replot:
        res = run_all(res, a.procs)
    write_table(res)
    if not a.no_plot:
        make_figure(res)


if __name__ == "__main__":
    main()
