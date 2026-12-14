#!/usr/bin/env python
"""
SGD preconditioned with a Gauss-Newton Hessian on the Gjini et al. (2026)
Lorenz-96 problems.

Setup, common to all variants: start from one prior draw v0 (as LM and the
SGD-style optimizers do), run the model once there, and estimate the Jacobian J
of the whitened residual r(v) = [R^-1/2 (G(phi(v)) - y); v] by forward
differences with a wide step h_J in each coordinate (n runs for n unknowns).
The Gauss-Newton Hessian of the loss L = 0.5 |r|^2 is H = J^T J. Both J and H
are then frozen. Each iteration takes the step

    v <- v - lr * H^-1 * g

and the variants differ only in where the stochastic gradient g comes from:

  "jacobian"  g = J^T r(v): one fresh noisy model run per iteration, mapped back
              through the frozen Jacobian. Uses all the statistics the model
              returns. (Gauss-Newton with a frozen Jacobian and a damped step.)
  "random"    g from central differences of the scalar loss along k random sign
              vectors, as in replicate_fig6_sgd.py (2k runs per iteration); only
              the step is preconditioned.
  "whitened"  the same, but in coordinates w = H^1/2 v: the random directions
              are H^-1/2 d, so the perturbations as well as the step follow the
              Hessian (2k runs per iteration).

With one unknown H is a number, so "random" and "whitened" are both ordinary
finite-difference gradient descent with the learning rate set by the Hessian.

Cost and stopping: every forward run is counted, including the Jacobian and the
one run per iteration at the current estimate, which also gives its RMSE (Eq. 36).
An experiment stops at the first estimate whose RMSE is below the target, or at
the paper's iteration cap (100 for one unknown, 150 for 40). The tuning rule is
that of replicate_fig6_sgd.py: reach the target in at least 90% of experiments
if any setting can, then fewest runs on average.

The figure compares against the caches of replicate_fig5_sgd.py,
replicate_fig6_sgd.py and lm_wide_step.py (run those first).

Usage:
    python precond_sgd.py            # run what is not cached yet, table, figure
    python precond_sgd.py --replot   # table and figure from the cache
    python precond_sgd.py --no-plot  # runs and table only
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

import lm_wide_step as lw
import replicate_fig5_sgd as f5
import replicate_fig6_sgd as f6

PROBLEMS, TARGETS, N_EXP, RELIABLE = lw.PROBLEMS, lw.TARGETS, lw.N_EXP, lw.RELIABLE
VARIANTS = ("jacobian", "whitened", "random")
LABELS = {"jacobian": "Precond. SGD, Jacobian gradient",
          "whitened": "Precond. SGD, whitened random directions",
          "random": "Precond. SGD, random directions"}
V_BOUND = 50.0

# Settings tried, per problem: (variant, h_J, h, lr, k). h is the finite-
# difference step of the random-direction gradients (None for "jacobian").
H_J = (0.3, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0)       # Jacobian steps, whitened units
LR_J = (0.2, 0.3, 0.5, 0.7, 1.0)
H_PRE = 8.0                                      # Jacobian step for the other two variants
CONFIGS = {p: [("jacobian", hj, None, lr, 0) for hj in H_J for lr in LR_J] for p in PROBLEMS}
# One unknown: 0.125 is the 0.5 forcing-unit step of replicate_fig5_sgd.py.
CONFIGS["const"] += [("random", H_PRE, 0.125, lr, 1) for lr in (0.3, 0.5, 1.0)]
CONFIGS["const"] += [("whitened", H_PRE, h, lr, 1) for h in (0.5, 1.0) for lr in (0.3, 0.5, 1.0)]
# 40 unknowns: 0.3 is the step of replicate_fig6_sgd.py. Larger learning rates
# diverged in screening (random: 0.05 and up; whitened: 0.1 and up).
CONFIGS["grid"] += [("random", H_PRE, 0.3, lr, 20) for lr in (0.01, 0.02)]
CONFIGS["grid"] += [("whitened", H_PRE, h, lr, k) for h in (0.5, 1.0) for lr in (0.02, 0.05)
                    for k in (10, 20)]

RESULTS = f5.HERE / "results"
CACHE = RESULTS / "precond_sgd_runs.pkl"
FIGURE = f5.HERE / "precond_sgd.png"


def psgd_task(task):
    prob, variant, h_j, h, lr, k, seed = task
    P = PROBLEMS[prob]
    np.random.seed(seed)
    v = np.random.normal(0, 1, size=P.n)             # same start as LM and SGD
    c = lw.Counted(P)
    sq2 = np.sqrt(2)                                 # the authors' r carries 1/sqrt(2)

    def loss(x):
        r = c._r(x)
        return r @ r                                 # = 0.5|R^-1/2(G-y)|^2 + 0.5|x|^2

    hit, pending, diverged = {}, list(TARGETS[::-1]), False
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sq2 * c.residual(v)
        J = sq2 * c.jac(v, "forward", h_j)
        H = J.T @ J
        if np.all(np.isfinite(H)):
            w, Q = np.linalg.eigh(H)
            H_inv = (Q / w) @ Q.T
            H_inv_sqrt = (Q / np.sqrt(w)) @ Q.T
        else:
            diverged = True
        for _ in range(P.max_nfev):
            if diverged:
                break
            while pending and c.trace[-1][1] < pending[0]:
                hit[pending.pop(0)] = (c.runs, P.to_phi(v))
            if not pending:
                break
            if variant == "jacobian":
                step = H_inv @ (J.T @ r)
            else:
                g = np.zeros(P.n)
                for _ in range(k):
                    d = np.random.choice((-1.0, 1.0), size=P.n)
                    u = H_inv_sqrt @ d if variant == "whitened" else d
                    g += (loss(v + h * u) - loss(v - h * u)) / (2 * h) * d
                step = (H_inv_sqrt if variant == "whitened" else H_inv) @ (g / k)
            v = v - lr * step
            if not np.all(np.isfinite(v)) or np.abs(v).max() > V_BOUND:
                diverged = True
                break
            r = sq2 * c.residual(v)
    return task, dict(hit=hit, total_runs=c.runs, diverged=diverged,
                      rmse=np.array([t[1] for t in c.trace]),
                      runs_at=np.array([t[0] for t in c.trace]),
                      phi_end=np.full(P.n, np.nan) if diverged else P.to_phi(v))


def run_all(res, n_proc):
    jobs = [(p, *cfg, s) for p in PROBLEMS for cfg in CONFIGS[p] for s in range(N_EXP)]
    jobs = [j for j in jobs if j not in res]
    random.Random(0).shuffle(jobs)
    if jobs:
        print(f"Running {len(jobs)} preconditioned-SGD runs on {n_proc} processes ...",
              flush=True)
        t0 = time.time()
        with mp.Pool(n_proc) as pool:
            for i, (key, val) in enumerate(pool.imap_unordered(psgd_task, jobs, 4), 1):
                res[key] = val
                if i % 1000 == 0 or i == len(jobs):
                    print(f"  {i}/{len(jobs)} done ({(time.time() - t0) / 60:.1f} min)",
                          flush=True)
        CACHE.write_bytes(pickle.dumps(res))
    return res


def summarise(res, prob, cfg, target):
    P = PROBLEMS[prob]
    runs = [res[(prob, *cfg, s)] for s in range(N_EXP)]
    ok = np.array([target in r["hit"] for r in runs])
    cost = np.array([r["hit"][target][0] if target in r["hit"] else r["total_runs"]
                     for r in runs], float)
    phi = np.array([r["hit"][target][1] if target in r["hit"] else r["phi_end"] for r in runs])
    return dict(cfg=cfg, ok=ok, runs=cost,
                err=np.sqrt(np.mean((phi - P.truth) ** 2, axis=-1)),
                diverged=np.array([r["diverged"] for r in runs]))


def _rank(d):
    ok = d["ok"].mean()
    return (ok < RELIABLE, -min(ok, RELIABLE), d["runs"].mean())


def best(res, prob, variant, target, h_j=None):
    """Tuned setting of a variant (optionally at a fixed Jacobian step)."""
    cands = [summarise(res, prob, cfg, target) for cfg in CONFIGS[prob]
             if cfg[0] == variant and (h_j is None or cfg[1] == h_j)]
    return min(cands, key=_rank)


def _setting(cfg):
    _, h_j, h, lr, k = cfg
    return f"hJ={h_j:g} lr={lr:g}" + ("" if h is None else f" h={h:g} k={k}")


def write_table(res):
    head = ("problem", "variant", "target_rmse", "tuned_setting", "success_pct", "mean_runs",
            "p05_runs", "p95_runs", "diverged_pct", "median_rms_err")
    rows, full = [head], [head]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for prob in PROBLEMS:
            for variant in VARIANTS:
                for t in TARGETS:
                    def row(d):
                        return (prob, variant, t, _setting(d["cfg"]),
                                f"{100 * d['ok'].mean():.0f}", f"{d['runs'].mean():.0f}",
                                f"{np.percentile(d['runs'], 5):.0f}",
                                f"{np.percentile(d['runs'], 95):.0f}",
                                f"{100 * d['diverged'].mean():.0f}",
                                f"{np.nanmedian(d['err']):.2f}")
                    rows.append(row(best(res, prob, variant, t)))
                    full += [row(summarise(res, prob, cfg, t)) for cfg in CONFIGS[prob]
                             if cfg[0] == variant]
    RESULTS.mkdir(exist_ok=True)
    for name, table in (("precond_sgd_summary.csv", rows), ("precond_sgd_all_settings.csv", full)):
        with open(RESULTS / name, "w", newline="") as fh:
            csv.writer(fh).writerows(table)
    width = [max(len(str(r[i])) for r in rows) for i in range(len(head))]
    for r in rows:
        print("  ".join(str(c).ljust(w) for c, w in zip(r, width)))
    print(f"(every setting: {RESULTS / 'precond_sgd_all_settings.csv'})")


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
    r5 = pickle.loads((RESULTS / "raw_runs.pkl").read_bytes())
    r6 = pickle.loads((RESULTS / "fig6_raw_runs.pkl").read_bytes())
    rlm = pickle.loads((RESULTS / "lm_wide_step_runs.pkl").read_bytes())
    others = {
        "const": {**f5.summarise_eki(r5), **f5.summarise_grad(r5, f5.H_MAIN)},
        "grid": {**f6.summarise_eki(r6, N_EXP),
                 **f6.summarise_grad(r6, N_EXP, f6.GRAD_METHODS, f6.K_GRID)}}
    old = (*f5.EKI_METHODS, *f5.GRAD_METHODS)
    # The new variants share the ink colour and are told apart by marker shape.
    mark = {"LM": "X", "jacobian": "*", "whitened": "^", "random": "v"}
    size = {"LM": 60, "jacobian": 150, "whitened": 62, "random": 62}

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6), width_ratios=[1, 1.45])
    fig.subplots_adjust(left=0.065, right=0.985, top=0.80, bottom=0.085, hspace=0.5,
                        wspace=0.15)
    for row, prob in enumerate(PROBLEMS):
        P = PROBLEMS[prob]
        # ---- Jacobian-gradient variant: success against the Jacobian step ----
        ax = axes[row, 0]
        xs = np.arange(len(H_J))
        for t, ls, mk in ((1.2, (0, (5, 1.5)), "s"), (1.0, "-", "o")):
            rate = [100 * best(res, prob, "jacobian", t, hj)["ok"].mean() for hj in H_J]
            ax.plot(xs, rate, color=INK, lw=2, ls=ls, marker=mk, ms=6.5,
                    markeredgecolor="white", markeredgewidth=1,
                    label=f"Jacobian-gradient variant, target RMSE {t:g}", zorder=3)
        rate = [100 * lw.summarise(rlm, prob, "forward", hj, 1.0)["ok"].mean() for hj in H_J]
        ax.plot(xs, rate, color="#9a9a9a", lw=1.6, marker="X", ms=6, markeredgecolor="white",
                markeredgewidth=0.8, label="LM, target RMSE 1", zorder=2)
        ax.set_xticks(xs, [f"{h:g}" for h in H_J])
        ax.set_ylim(-4, 105)
        ax.set_ylabel("Experiments reaching target (%)")
        ax.set_xlabel("Jacobian step $h_J$ (whitened units); best learning rate at each step")
        if row == 0:
            ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.04), fontsize=8,
                      handlelength=2.6)
        ax.text(0, 1.04, f"{P.label}: does it reach the target?",
                transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="bottom")
        # ---- cost against the other methods ----
        ax = axes[row, 1]
        names = (*old, "LM", *VARIANTS)
        offs = (np.arange(len(names)) - (len(names) - 1) / 2) * 0.072
        for g, t in enumerate(TARGETS):
            for j, m in enumerate(names):
                if m == "LM":
                    d = lw.best_forward(rlm, prob, t)[1]
                elif m in VARIANTS:
                    d = best(res, prob, m, t)
                else:
                    d = others[prob][(m, t)]
                col = C[m] if m in C else INK
                lo, hi = np.percentile(d["runs"], [5, 95])
                x = g + offs[j]
                ax.plot([x, x], [lo, hi], color=col, lw=1.6, solid_capstyle="round", zorder=2)
                reliable = d["ok"].mean() >= RELIABLE
                ax.scatter(x, d["runs"].mean(), zorder=3, s=size.get(m, 44),
                           marker=mark.get(m, "D" if m in f5.GRAD_METHODS else "o"),
                           facecolor=col if reliable else "white",
                           edgecolor="white" if reliable else col,
                           linewidth=1 if reliable else 1.5)
        ax.set_yscale("log")
        ax.set_xticks(range(len(TARGETS)), [f"{t:g}" for t in TARGETS])
        ax.set_xlim(-0.55, len(TARGETS) - 0.45)
        ax.set_xlabel("Target RMSE")
        ax.set_ylabel("Forward model runs")
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", length=0)
        ax.text(0, 1.04, f"{P.label}: cost to reach the target", transform=ax.transAxes,
                fontsize=10.5, fontweight="bold", va="bottom")
    h1 = [Line2D([], [], ls="none", ms=7, color=C[m], markeredgecolor="white",
                 marker="D" if m in f5.GRAD_METHODS else "o", label=m) for m in old]
    h1.append(Line2D([], [], ls="none", ms=9, marker="X", color=C["LM"],
                     markeredgecolor="white", label="LM, wide step"))
    h2 = [Line2D([], [], ls="none", ms=13 if v == "jacobian" else 8, marker=mark[v], color=INK,
                 markeredgecolor="white", label=LABELS[v]) for v in VARIANTS]
    h2.append(Line2D([], [], ls="none", ms=7, marker="o", markerfacecolor="white",
                     markeredgecolor=MUTED, markeredgewidth=1.5,
                     label=f"open marker: reaches target in < {100 * RELIABLE:.0f}% of experiments"))
    fig.legend(handles=h1, loc="upper center", ncol=len(h1), fontsize=9.5,
               bbox_to_anchor=(0.5, 0.925), columnspacing=1.4, handletextpad=0.3)
    fig.legend(handles=h2, loc="upper center", ncol=len(h2), fontsize=9.5,
               bbox_to_anchor=(0.5, 0.89), columnspacing=1.4, handletextpad=0.3)
    fig.suptitle("SGD preconditioned with a frozen Gauss-Newton Hessian on the "
                 "Gjini et al. (2026) Lorenz-96 problems", fontsize=12.5, fontweight="bold",
                 y=0.985)
    fig.text(0.5, 0.955, f"{N_EXP} experiments each. Right: mean and 5th–95th percentile of "
             "forward runs at each method's tuned setting; experiments that miss the target "
             "count their full cost.\nPreconditioned SGD and LM count every run (Jacobian "
             "included); the ensemble and plain SGD-style methods exclude one RMSE-check run "
             "per iteration, as in the paper.",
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
