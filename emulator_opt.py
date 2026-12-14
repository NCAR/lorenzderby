#!/usr/bin/env python
"""
Emulate-then-optimise on the Gjini et al. (2026) Lorenz-96 problems.

Instead of differentiating the chaotic forward model, fit a smooth emulator of
its statistics to a set of forward runs, then minimise the emulated loss
L(v) = 0.5 |R^-1/2 (G_emu(v) - y)|^2 + 0.5 |v|^2 with a gradient method, using
the emulator's exact gradient. Emulator evaluations are free; only forward
model runs are counted.

Procedure for one experiment:
  1. run the model at n0 draws from the prior (the initial design);
  2. fit the emulator to every run made so far;
  3. minimise the emulated loss;
  4. run the model once at that minimiser: its RMSE (Eq. 36) is the stopping
     check, and the run joins the training set;
  5. optionally add m more runs scattered around the minimiser (sd 0.5 in
     whitened units); go to 2 until the RMSE check passes or 40 rounds are done.

Emulators:
  "gp"         Gaussian process on the whitened residuals, kernel = constant +
               linear + squared-exponential, one set of hyperparameters shared
               by all outputs, fitted by maximum marginal likelihood. Knows
               nothing about the model.
  "linear"     the same without the squared-exponential part (Bayesian linear
               regression). Knows nothing about the model.
  "symmetric"  (40 unknowns only) uses the translation symmetry of Lorenz-96:
               the time-mean and standard deviation at grid point l are one
               quadratic function of the forcing at l-4..l+4, shared by all 40
               grid points, so each forward run supplies 40 training samples.

Step 3 uses Gauss-Newton/Levenberg-Marquardt on the emulator by default
("gn"); "adam" (3000 Adam steps from the better of the prior mean and the last
minimiser) is run for the best settings to show the choice does not matter.

Every forward run is counted. The tuning rule is that of replicate_fig6_sgd.py.
The figure compares against the caches of replicate_fig5_sgd.py,
replicate_fig6_sgd.py, lm_wide_step.py and precond_sgd.py (run those first).

Usage:
    python emulator_opt.py            # run what is not cached yet, table, figure
    python emulator_opt.py --replot   # table and figure from the cache
    python emulator_opt.py --no-plot  # runs and table only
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
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import least_squares, minimize

import lm_wide_step as lw
import precond_sgd as ps
import replicate_fig5_sgd as f5
import replicate_fig6_sgd as f6

PROBLEMS, TARGETS, N_EXP, RELIABLE = lw.PROBLEMS, lw.TARGETS, lw.N_EXP, lw.RELIABLE
EMULATORS = ("gp", "linear", "symmetric")
LABELS = {"gp": "Emulator: Gaussian process", "linear": "Emulator: linear",
          "symmetric": "Emulator: symmetry-aware quadratic"}
MAX_ROUNDS = 40
SIGMA_LOCAL = 0.5          # spread of the optional extra runs around the minimiser
WINDOW = 4                 # half-width of the forcing stencil of the symmetric emulator
ADAM_STEPS, ADAM_LR = 3000, 0.05

# Settings tried, per problem: (emulator, n0, m, inner optimiser)
N0 = {"const": (2, 3, 5, 8), "grid": (20, 41, 60, 80, 120)}
N0_SYM = (1, 2, 3, 5, 10, 20)
CONFIGS = {
    "const": [(e, n0, 0, "gn") for e in ("gp", "linear") for n0 in N0["const"]]
             + [("gp", 3, 0, "adam")],
    "grid": [(e, n0, m, "gn") for e in ("gp", "linear") for n0 in N0["grid"] for m in (0, 10)]
            + [("symmetric", n0, 0, "gn") for n0 in N0_SYM]
            + [("gp", 80, 0, "adam"), ("symmetric", 3, 0, "adam")],
}

RESULTS = f5.HERE / "results"
CACHE = RESULTS / "emulator_runs.pkl"
FIGURE = f5.HERE / "emulator_opt.png"


# --------------------------------------------------------------------------
# Emulators: fit(X, S) on inputs X (N, n) and whitened residuals S (N, n_y);
# s(v) predicts the whitened residual, jac(v) its exact Jacobian.
# --------------------------------------------------------------------------
class GPEmulator:
    def __init__(self, rbf=True):
        self.rbf = rbf
        self.theta = np.log([10.0, 0.5, 5.0, 7.0, 0.6])   # c0, c_lin, c_rbf, length, noise
        self.fitted = False

    def _K(self, th, A, B):
        c0, cl, cf, ell, _ = np.exp(th)
        K = c0 + cl * A @ B.T
        if self.rbf:
            d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T
            K = K + cf * np.exp(-0.5 * d2 / ell ** 2)
        return K

    def _nll(self, th):
        K = self._K(th, self.X, self.X) + np.exp(th[-1]) * np.eye(len(self.X))
        try:
            c = cho_factor(K, lower=True)
        except np.linalg.LinAlgError:
            return 1e12
        return (0.5 * (self.S * cho_solve(c, self.S)).sum()
                + self.S.shape[1] * np.log(np.diag(c[0])).sum())

    def fit(self, X, S):
        self.X, self.S = X, S
        bounds = [(-6, 8), (-6, 8), (-6, 8), (-1, 4), (-4, 3)]
        r = minimize(self._nll, self.theta, method="L-BFGS-B", bounds=bounds,
                     options=dict(maxiter=15 if self.fitted else 40))
        self.theta, self.fitted = r.x, True
        K = self._K(self.theta, X, X) + np.exp(self.theta[-1]) * np.eye(len(X))
        self.alpha = cho_solve(cho_factor(K, lower=True), S)

    def s(self, v):
        return (self._K(self.theta, v[None], self.X) @ self.alpha)[0]

    def jac(self, v):
        _, cl, cf, ell, _ = np.exp(self.theta)
        dk = cl * self.X
        if self.rbf:
            diff = v[None] - self.X
            dk = dk - (cf * np.exp(-0.5 * (diff ** 2).sum(1) / ell ** 2) / ell ** 2)[:, None] * diff
        return self.alpha.T @ dk


class SymmetricEmulator:
    """One quadratic of the forcing stencil gives (mean_l, std_l) at every l."""

    def __init__(self, P, w=WINDOW, ridge=1e-2):
        self.P, self.n, self.m, self.ridge = P, P.n, 2 * w + 1, ridge
        self.idx = (np.arange(P.n)[:, None] + np.arange(-w, w + 1)[None]) % P.n
        self.iu = np.triu_indices(self.m)
        self.R_sqrt = np.linalg.inv(P.Rsi)

    def _features(self, Z):
        return np.concatenate([np.ones((len(Z), 1)), Z, Z[:, self.iu[0]] * Z[:, self.iu[1]]], 1)

    def _z(self, v):
        return ((self.P.Bs @ v + self.P.MU)[self.idx] - 8.0) / 3.0          # (n, m)

    def fit(self, X, S):
        G = S @ self.R_sqrt.T + self.P.Y                                     # raw statistics
        Z = np.concatenate([self._z(x) for x in X])
        T = np.stack([G[:, :self.n].ravel(), G[:, self.n:].ravel()], 1)
        F = self._features(Z)
        p = F.shape[1]
        self.W = np.linalg.lstsq(np.r_[F, self.ridge * np.eye(p)],
                                 np.r_[T, np.zeros((p, 2))], rcond=None)[0]
        # symmetric matrices of the quadratic part, for the gradient
        self.C = np.zeros((2, self.m, self.m))
        for o in range(2):
            self.C[o][self.iu] = self.W[1 + self.m:, o]
            self.C[o] = self.C[o] + self.C[o].T

    def s(self, v):
        out = self._features(self._z(v)) @ self.W
        return self.P.Rsi @ (np.r_[out[:, 0], out[:, 1]] - self.P.Y)

    def jac(self, v):
        Z = self._z(v)
        Jg = np.zeros((2 * self.n, self.n))
        rows = np.arange(self.n)[:, None]
        for o in range(2):
            Jg[o * self.n + rows, self.idx] = (self.W[1:1 + self.m, o] + Z @ self.C[o]) / 3.0
        return self.P.Rsi @ Jg @ self.P.Bs


def make_emulator(name, P):
    return SymmetricEmulator(P) if name == "symmetric" else GPEmulator(rbf=(name == "gp"))


def emulated_loss(emu, v):
    s = emu.s(v)
    return 0.5 * (s @ s + v @ v)


def minimise_emulated(emu, starts, inner, n):
    if inner == "gn":
        best = None
        for v0 in starts:
            r = least_squares(lambda v: np.r_[emu.s(v), v], v0, method="lm", max_nfev=200,
                              jac=lambda v: np.r_[emu.jac(v), np.eye(n)])
            if best is None or r.cost < best.cost:
                best = r
        return best.x
    v = min(starts, key=lambda x: emulated_loss(emu, x)).copy()
    opt = f5.Optimizer("Adam", ADAM_LR)                # adds the prior gradient itself
    for _ in range(ADAM_STEPS):
        v = opt.step(v, emu.jac(v).T @ emu.s(v))
    return v


# --------------------------------------------------------------------------
def emulator_task(task):
    prob, name, n0, m, inner, seed = task
    P = PROBLEMS[prob]
    np.random.seed(seed)
    c = lw.Counted(P)
    n_y, sq2 = len(P.Y), np.sqrt(2)

    def model(v):                                     # one counted run -> whitened residual
        return sq2 * c._r(v)[:n_y]

    hit, pending, rmse, runs_at = {}, list(TARGETS[::-1]), [], []
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        X = np.random.normal(0, 1, size=(n0, P.n))
        S = np.array([model(x) for x in X])
        emu, v = make_emulator(name, P), np.zeros(P.n)
        for _ in range(MAX_ROUNDS):
            emu.fit(X, S)
            v_new = minimise_emulated(emu, [np.zeros(P.n), v], inner, P.n)
            if not np.all(np.isfinite(v_new)):
                v_new = v + SIGMA_LOCAL * np.random.normal(0, 1, size=P.n)
            v = v_new
            s = model(v)
            rmse.append(float(np.linalg.norm(s) / np.sqrt(n_y)))
            runs_at.append(c.runs)
            while pending and rmse[-1] < pending[0]:
                hit[pending.pop(0)] = (c.runs, P.to_phi(v))
            if not pending:
                break
            X, S = np.r_[X, v[None]], np.r_[S, s[None]]
            if m:
                Xn = v + SIGMA_LOCAL * np.random.normal(0, 1, size=(m, P.n))
                X, S = np.r_[X, Xn], np.r_[S, np.array([model(x) for x in Xn])]
    return task, dict(hit=hit, total_runs=c.runs, rmse=np.array(rmse),
                      runs_at=np.array(runs_at), phi_end=P.to_phi(v))


def run_all(res, n_proc):
    jobs = [(p, *cfg, s) for p in PROBLEMS for cfg in CONFIGS[p] for s in range(N_EXP)]
    jobs = [j for j in jobs if j not in res]
    random.Random(0).shuffle(jobs)
    if jobs:
        print(f"Running {len(jobs)} emulator experiments on {n_proc} processes ...", flush=True)
        t0, last = time.time(), time.time()
        with mp.Pool(n_proc) as pool:
            for i, (key, val) in enumerate(pool.imap_unordered(emulator_task, jobs, 2), 1):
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
    return dict(cfg=cfg, ok=ok, runs=cost,
                err=np.sqrt(np.mean((phi - P.truth) ** 2, axis=-1)),
                first=np.array([r["rmse"][0] for r in runs]))


def _rank(d):
    ok = d["ok"].mean()
    return (ok < RELIABLE, -min(ok, RELIABLE), d["runs"].mean())


def best(res, prob, emu, target, inner="gn"):
    cands = [summarise(res, prob, cfg, target) for cfg in CONFIGS[prob]
             if cfg[0] == emu and cfg[3] == inner]
    return min(cands, key=_rank) if cands else None


def write_table(res):
    head = ("problem", "emulator", "inner_optimiser", "target_rmse", "n0", "extra_runs_per_round",
            "success_pct", "mean_runs", "p05_runs", "p95_runs", "median_first_check_rmse",
            "median_rms_err")

    def row(prob, d, t):
        e, n0, m, inner = d["cfg"]
        return (prob, e, inner, t, n0, m, f"{100 * d['ok'].mean():.0f}",
                f"{d['runs'].mean():.0f}", f"{np.percentile(d['runs'], 5):.0f}",
                f"{np.percentile(d['runs'], 95):.0f}", f"{np.median(d['first']):.2f}",
                f"{np.nanmedian(d['err']):.2f}")

    rows, full = [head], [head]
    for prob in PROBLEMS:
        for e in EMULATORS:
            for t in TARGETS:
                d = best(res, prob, e, t)
                if d is not None:
                    rows.append(row(prob, d, t))
        for cfg in CONFIGS[prob]:
            full += [row(prob, summarise(res, prob, cfg, t), t) for t in TARGETS]
    RESULTS.mkdir(exist_ok=True)
    for name, table in (("emulator_summary.csv", rows), ("emulator_all_settings.csv", full)):
        with open(RESULTS / name, "w", newline="") as fh:
            csv.writer(fh).writerows(table)
    width = [max(len(str(r[i])) for r in rows) for i in range(len(head))]
    for r in rows:
        print("  ".join(str(c).ljust(w) for c, w in zip(r, width)))
    print("Adam instead of Gauss-Newton on the emulator, target RMSE 1 (same settings):")
    for prob in PROBLEMS:
        for cfg in CONFIGS[prob]:
            if cfg[3] == "adam":
                a = summarise(res, prob, cfg, 1.0)
                g = summarise(res, prob, (*cfg[:3], "gn"), 1.0)
                print(f"  {prob:5s} {cfg[0]:9s} n0={cfg[1]:<3d} Adam: {a['runs'].mean():.0f} runs, "
                      f"{100 * a['ok'].mean():.0f}%   Gauss-Newton: {g['runs'].mean():.0f} runs, "
                      f"{100 * g['ok'].mean():.0f}%")
    print(f"(every setting: {RESULTS / 'emulator_all_settings.csv'})")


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
    rps = pickle.loads(ps.CACHE.read_bytes())
    others = {
        "const": {**f5.summarise_eki(r5), **f5.summarise_grad(r5, f5.H_MAIN)},
        "grid": {**f6.summarise_eki(r6, N_EXP),
                 **f6.summarise_grad(r6, N_EXP, f6.GRAD_METHODS, f6.K_GRID)}}
    old = (*f5.EKI_METHODS, *f5.GRAD_METHODS)
    # Methods added after the paper share the ink colour; marker shape tells them apart.
    mark = {"LM": "X", "psgd": "*", "gp": "s", "linear": "<", "symmetric": "P"}
    size = {"LM": 60, "psgd": 150, "gp": 52, "linear": 62, "symmetric": 80}
    style = {"gp": "-", "linear": (0, (5, 1.5)), "symmetric": (0, (1, 1.2))}

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6), width_ratios=[1, 1.45])
    fig.subplots_adjust(left=0.065, right=0.985, top=0.80, bottom=0.085, hspace=0.5,
                        wspace=0.15)
    for row, prob in enumerate(PROBLEMS):
        P = PROBLEMS[prob]
        # ---- cost against the size of the initial design ----
        ax = axes[row, 0]
        for e in EMULATORS:
            n0s = sorted({cfg[1] for cfg in CONFIGS[prob] if cfg[0] == e and cfg[3] == "gn"})
            if not n0s:
                continue
            ds = [summarise(res, prob, (e, n0, 0, "gn"), 1.0) for n0 in n0s]
            ax.plot(n0s, [d["runs"].mean() for d in ds], color=INK, lw=1.8, ls=style[e], zorder=2)
            for n0, d in zip(n0s, ds):
                rel = d["ok"].mean() >= RELIABLE
                ax.scatter(n0, d["runs"].mean(), s=size[e], marker=mark[e], zorder=3,
                           facecolor=INK if rel else "white",
                           edgecolor="white" if rel else INK, linewidth=1 if rel else 1.5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ticks = sorted({cfg[1] for cfg in CONFIGS[prob] if cfg[3] == "gn"})
        ax.set_xticks(ticks, [str(t) for t in ticks])
        yt = [t for t in (5, 6, 8, 10, 12, 20, 50, 100) if ax.get_ylim()[0] <= t <= ax.get_ylim()[1]]
        if prob == "grid":
            yt = [t for t in yt if t in (5, 10, 20, 50, 100)]
        ax.set_yticks(yt, [str(t) for t in yt])
        ax.minorticks_off()
        lo, hi = ax.get_ylim()
        ax.plot([max(ticks[0], lo), min(ticks[-1], hi)], [max(ticks[0], lo), min(ticks[-1], hi)],
                color=MUTED, lw=1, ls=":", zorder=1)
        ax.set_xlabel("Initial design: forward runs at prior draws, $n_0$")
        ax.set_ylabel("Mean forward runs to RMSE 1")
        ax.text(0, 1.04, f"{P.label}: cost against initial design size",
                transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="bottom")
        ax.text(0.03, 0.93, "dotted: the initial design alone", transform=ax.transAxes,
                ha="left", fontsize=8, color=MUTED)
        # ---- cost against the other methods ----
        ax = axes[row, 1]
        names = (*old, "LM", "psgd", *[e for e in EMULATORS if best(res, prob, e, 1.0)])
        offs = (np.arange(len(names)) - (len(names) - 1) / 2) * 0.068
        for g, t in enumerate(TARGETS):
            for j, mth in enumerate(names):
                if mth == "LM":
                    d = lw.best_forward(rlm, prob, t)[1]
                elif mth == "psgd":
                    d = ps.best(rps, prob, "jacobian", t)
                elif mth in EMULATORS:
                    d = best(res, prob, mth, t)
                else:
                    d = others[prob][(mth, t)]
                col = C[mth] if mth in C else INK
                lo, hi = np.percentile(d["runs"], [5, 95])
                x = g + offs[j]
                ax.plot([x, x], [lo, hi], color=col, lw=1.6, solid_capstyle="round", zorder=2)
                rel = d["ok"].mean() >= RELIABLE
                ax.scatter(x, d["runs"].mean(), zorder=3, s=size.get(mth, 44),
                           marker=mark.get(mth, "D" if mth in f5.GRAD_METHODS else "o"),
                           facecolor=col if rel else "white", edgecolor="white" if rel else col,
                           linewidth=1 if rel else 1.5)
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
    h1.append(Line2D([], [], ls="none", ms=13, marker="*", color=INK, markeredgecolor="white",
                     label="Precond. SGD"))
    h2 = [Line2D([], [], ls=style[e], lw=1.8, ms=8, marker=mark[e], color=INK,
                 markeredgecolor="white", label=LABELS[e]) for e in EMULATORS]
    h2.append(Line2D([], [], ls="none", ms=7, marker="o", markerfacecolor="white",
                     markeredgecolor=MUTED, markeredgewidth=1.5,
                     label=f"open marker: reaches target in < {100 * RELIABLE:.0f}% of experiments"))
    fig.legend(handles=h1, loc="upper center", ncol=len(h1), fontsize=9.5,
               bbox_to_anchor=(0.5, 0.925), columnspacing=1.3, handletextpad=0.3)
    fig.legend(handles=h2, loc="upper center", ncol=len(h2), fontsize=9.5,
               bbox_to_anchor=(0.5, 0.89), columnspacing=1.6, handlelength=3.2)
    fig.suptitle("Emulate, then optimise the emulator with gradients: "
                 "Gjini et al. (2026) Lorenz-96 problems", fontsize=12.5, fontweight="bold",
                 y=0.985)
    fig.text(0.5, 0.955, f"{N_EXP} experiments each. Left: emulators refitted after each check "
             "run, no extra runs per round. Right: mean and 5th–95th percentile of forward runs "
             "at each method's tuned setting.\nEmulators, preconditioned SGD and LM count every "
             "run; the ensemble and plain SGD-style methods exclude one RMSE-check run per "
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
    res = pickle.loads(CACHE.read_bytes()) if CACHE.exists() else {}
    if not a.replot:
        res = run_all(res, a.procs)
    write_table(res)
    if not a.no_plot:
        make_figure(res)


if __name__ == "__main__":
    main()
