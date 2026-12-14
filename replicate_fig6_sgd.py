#!/usr/bin/env python
"""
Replicate Figure 6 of Gjini et al. (2026), "The Ensemble Kalman Inversion Race"
(JAMES, doi:10.1029/2025MS005629), and add SGD-style optimizers to the race.

Test problem (Section 4.3 of the paper): estimate the 40 grid-point values of a
spatially varying forcing phi_l = 8 + 6 sin(4 pi l / 40) of a 40-variable
Lorenz-96 model from 80 noisy time-averaged statistics (means and standard
deviations over a 50-time-unit window).

The forward model, the data, and the TEKI / ETKI / UKI / IEKF implementations are
used unmodified from the authors' Zenodo archive
(https://zenodo.org/records/20187444, rgjini/the-eki-race v0.1.1). The experiment
loops follow main/run_ml96_exp.py from that archive, with one economy: each
ensemble run is carried to the strictest target (RMSE 1) once, and the costs for
RMSE 1.1 and 1.2 are read off the same RMSE history instead of from two more
runs. The iteration does not depend on the target, so this is the same
experiment; only the random-number stream of later ensemble sizes differs.

Added here: plain SGD, SGD with momentum, Adam and AdamW, as in
replicate_fig5_sgd.py. They minimise the same regularised loss (Eq. 2) in the
same whitened coordinates v = B^-1/2 (phi - m), start from one prior draw and
stop on the same accuracy-based criterion.

Gradients for the SGD-style optimizers:
  * random-direction central differences (SPSA): k random sign vectors d, two
    forward runs each, g = mean[(L(v + h d) - L(v - h d)) / (2h) d]. This costs
    2k runs per iteration; k is tuned together with the learning rate, as the
    paper tunes the ensemble size;
  * the exact gradient of the sampled loss from a discrete adjoint of the RK4
    integration, which is what backpropagation through the 5400-step rollout
    would return. Shown for comparison in panel (f).

Tuning rule (ensemble size for the ensemble methods; learning rate and k for the
SGD-style optimizers): the paper picks the setting with the fewest forward runs
on average, counting a failed experiment at the iteration cap. That rule assumes
failing is expensive. With k = 5 an SGD-style run that fails costs only 1500
runs, less than one that succeeds with k = 20, so the bare rule would select
settings that almost never reach the target. Here a setting must first reach the
target in at least 90% of experiments (or, if none does, have the highest success
rate); the fewest average runs decides among those. For the ensemble methods
this gives the paper's choice whenever the cheapest ensemble size is reliable.

Cost accounting follows the paper's code: the single forward run used each
iteration to check the RMSE of the current estimate is not counted, for any
method.

Usage:
    python replicate_fig6_sgd.py              # run what is not cached yet, then plot
    python replicate_fig6_sgd.py --replot     # only redraw the figure from the cache
    python replicate_fig6_sgd.py --n-exp 20   # fewer experiments (quick look)
"""
import argparse
import contextlib
import csv
import io
import multiprocessing as mp
import os
import pickle
import random
import time
import warnings

import numpy as np
from numba import njit
from scipy.optimize import least_squares

# Importing the Figure 5 script fetches the Zenodo code and puts it on sys.path.
from replicate_fig5_sgd import CODE, COLORS, EKA, GRID, HERE, INK, MUTED, Optimizer
import l96.mL96_model as ml96  # noqa: E402  (Gjini et al. code)

# --------------------------------------------------------------------------
# Problem setup, as in run_ml96_exp.model_setup()
# --------------------------------------------------------------------------
DATA = CODE / "l96" / "mp" / "data"
NX, DT, T_SIM, SPINUP = 40, 0.01, 54, 4
X0 = np.loadtxt(DATA / "x0.txt", delimiter=",")
IC_COV_SQRT = np.loadtxt(DATA / "ic_cov_sqrt.txt", delimiter=",")
Y = np.loadtxt(DATA / "y.txt", delimiter=",")
R = np.loadtxt(DATA / "R.txt", delimiter=",")
MU = np.loadtxt(DATA / "mu.txt", delimiter=",")          # prior mean, 8 everywhere
B = np.loadtxt(DATA / "B.txt", delimiter=",")            # prior covariance, Eq. 35
ARGS = (X0, DT, T_SIM, IC_COV_SQRT)
R_SQRT_INV = EKA.matrix_inv_sqrt(R)
B_SQRT = EKA.matrix_sqrt(B)
N_Y = len(Y)
PHI_TRUE = 8 + 6 * np.sin(4 * np.pi * np.arange(NX) / NX)

# --------------------------------------------------------------------------
# Experiment configuration
# --------------------------------------------------------------------------
TARGETS = (1.0, 1.1, 1.2)
MAX_ITER = 150                                # as in the paper's code for this problem
NE_VALS = {"TEKI": np.arange(60, 200, 5), "ETKI": np.arange(45, 200, 5),
           "IEKF": np.arange(45, 200, 5), "UKI": np.array([2 * NX + 1])}
EKI_METHODS = ("TEKI", "ETKI", "UKI", "IEKF")

GRAD_METHODS = ("SGD", "SGD+mom", "Adam", "AdamW")
ADAMW_DECAY = 0.01      # torch default. The prior-matched value 1.0 used for the
                        # one-parameter problem stalls near RMSE 2 here (pilot runs).
# Grids narrowed after screening a wider one on the first 20 experiments: SGD at
# lr 2e-3 diverged, Adam/AdamW at lr 0.5 were slower at every k, SGD+mom at 3e-4
# was unstable, and k = 5 was too noisy to reach RMSE 1 within the iteration cap.
LR_GRID = {"SGD": (1e-3, 1.5e-3), "SGD+mom": (1e-4, 2e-4),
           "Adam": (0.2, 0.3), "AdamW": (0.2, 0.3)}
K_GRID = (10, 20)                             # random directions per gradient
RELIABLE = 0.9                                # success rate a tuned setting should reach
H_FD = 0.3                                    # FD half-width per whitened coordinate
EXACT = "exact"
EXACT_METHODS = ("SGD", "Adam")               # optimizers also run on exact gradients
EXACT_COST = 3                                # adjoint gradient ~ 3 forward runs
V_BOUND = 50.0                                # |v| beyond this = diverged

RESULTS = HERE / "results"
FIGURE = HERE / "fig6_replication_with_sgd.png"


# --------------------------------------------------------------------------
# Loss, RMSE and gradients
# --------------------------------------------------------------------------
def to_phi(v):
    return B_SQRT @ v + MU


def _rmse_of(output):
    return np.linalg.norm(R_SQRT_INV @ (Y - output)) / np.sqrt(N_Y)


def misfit(v):
    """Data misfit 0.5*||R^-1/2 (G(phi) - y)||^2 from one noisy forward run."""
    r = R_SQRT_INV @ (ml96.G(to_phi(v), *ARGS) - Y)
    return 0.5 * r @ r


def rmse(v):
    """Eq. 36 of the paper, from one noisy forward run."""
    return _rmse_of(ml96.G(to_phi(v), *ARGS))


def misfit_grad_random(v, k):
    """SPSA: central differences along k random sign vectors (2k forward runs)."""
    g = np.zeros(NX)
    for _ in range(k):
        d = np.random.choice((-1.0, 1.0), size=NX)
        g += (misfit(v + H_FD * d) - misfit(v - H_FD * d)) / (2 * H_FD) * d
    return g / k


@njit
def _jac_t(x, w):
    """Transpose of the L96 Jacobian at x applied to w."""
    n = len(x)
    out = np.empty(n)
    for j in range(n):
        out[j] = (-w[j] + w[j - 1] * x[j - 2] - w[(j + 2) % n] * x[(j + 1) % n]
                  + w[(j + 1) % n] * (x[(j + 2) % n] - x[j - 1]))
    return out


@njit
def _adjoint(phi, X, dt, i0, c_mean, c_std, mean):
    """Reverse sweep through the RK4 trajectory X: gradient with respect to the
    forcing of a loss whose derivative with respect to X[i], i >= i0, is
    c_mean + c_std * (X[i] - mean)."""
    n = X.shape[0]
    lam = c_mean + c_std * (X[n - 1] - mean)
    g = np.zeros(X.shape[1])
    for i in range(n - 2, -1, -1):
        x = X[i]
        x2 = x + 0.5 * dt * ml96.lorenz(phi, x)
        x3 = x + 0.5 * dt * ml96.lorenz(phi, x2)
        x4 = x + dt * ml96.lorenz(phi, x3)
        k4 = dt / 6.0 * lam
        b4 = _jac_t(x4, k4)
        k3 = dt / 3.0 * lam + dt * b4
        b3 = _jac_t(x3, k3)
        k2 = dt / 3.0 * lam + 0.5 * dt * b3
        b2 = _jac_t(x2, k2)
        k1 = dt / 6.0 * lam + 0.5 * dt * b2
        g += k1 + k2 + k3 + k4
        lam = lam + _jac_t(x, k1) + b2 + b3 + b4
        if i >= i0:
            lam += c_mean + c_std * (X[i] - mean)
    return g


def misfit_grad_exact(v, x_init=None):
    """Exact d(misfit)/dv for one noise draw (same forward model as ml96.G)."""
    if x_init is None:
        x_init = X0 + IC_COV_SQRT @ np.random.normal(0, 1, size=NX)
    phi = to_phi(v)
    X = ml96.runge_kutta_v(phi, x_init, DT, T_SIM)
    i0 = int(SPINUP / DT)
    W = X[i0:]
    mean, std = W.mean(0), W.std(0, ddof=1)
    a = R_SQRT_INV.T @ (R_SQRT_INV @ (np.concatenate((mean, std)) - Y))
    g_phi = _adjoint(phi, X, DT, i0, a[:NX] / len(W), a[NX:] / ((len(W) - 1) * std), mean)
    return B_SQRT.T @ g_phi


# --------------------------------------------------------------------------
# Worker tasks
# --------------------------------------------------------------------------
class Recorder:
    """Wraps the forward model to log the RMSE of the ensemble mean. The Zenodo
    routines call the model once for the initial mean and then, per iteration,
    n_e times for the ensemble and once for the new mean."""

    def __init__(self, ne):
        self.ne, self.calls, self.hist = ne, 0, []

    def __call__(self, phi, *args):
        out = ml96.G(phi, *args)
        if self.calls % (self.ne + 1) == 0:
            self.hist.append(_rmse_of(out))
        self.calls += 1
        return out


def eki_task(task):
    """One experiment of an ensemble method, looping over ensemble sizes like
    run_teki / run_etki / run_iekf / run_uki in the Zenodo archive."""
    method, seed = task
    np.random.seed(seed)
    kw = dict(min_rmse=min(TARGETS), method="rmse", tol_x=1e-4, tol_f=1e-4,
              max_iter=MAX_ITER)
    out = []
    with contextlib.redirect_stdout(io.StringIO()), np.errstate(all="ignore"):
        for ne in NE_VALS[method]:
            rec = Recorder(int(ne))
            try:
                if method == "UKI":
                    u, _, _ = EKA.UKI(rec, ARGS, Y, R, MU, B, **kw)
                    est = u[:, 0]
                else:
                    fn = {"TEKI": EKA.TEKI, "ETKI": EKA.ETKI, "IEKF": EKA.IEKF}[method]
                    u, _, _ = fn(rec, np.random.normal(0, 1, size=(NX, ne)), ARGS, Y, R,
                                 MU, B, **kw)
                    est = u.mean(1)
            except (np.linalg.LinAlgError, ValueError):
                est = np.full(NX, np.nan)
            out.append(dict(ne=int(ne), rmse=np.array(rec.hist[1:]), phi=est))
    return task, out


def lm_task(seed):
    """Levenberg-Marquardt with finite differences, as run_lmfd in the archive."""
    np.random.seed(seed)
    u = np.random.normal(0, 1, size=NX)
    sol = least_squares(ml96.r, u, args=(*ARGS, Y, R_SQRT_INV, MU, B_SQRT),
                        method="lm", xtol=1e-8, ftol=1e-8)
    return seed, dict(phi=to_phi(sol.x), nfev=sol.nfev, rmse=float(rmse(sol.x)),
                      moved=float(np.linalg.norm(sol.x - u) / np.linalg.norm(u)))


def grad_task(task):
    """One experiment of an SGD-style optimizer, run until the strictest target
    is met; laxer targets are read off the same trajectory."""
    name, lr, k, seed = task
    np.random.seed(seed)
    v = np.random.normal(0, 1, size=NX)            # one prior draw, as for LM
    opt = Optimizer(name, lr, weight_decay=ADAMW_DECAY)
    hist, at_hit, pending, diverged = [], {}, list(TARGETS[::-1]), False
    with np.errstate(all="ignore"):
        for _ in range(MAX_ITER):
            g = misfit_grad_exact(v) if k == EXACT else misfit_grad_random(v, k)
            v = opt.step(v, g)
            if not np.all(np.isfinite(v)) or np.abs(v).max() > V_BOUND:
                diverged = True
                break
            hist.append(float(rmse(v)))
            while pending and hist[-1] < pending[0]:
                at_hit[pending.pop(0)] = to_phi(v)
            if not pending:
                break
    last = np.full(NX, np.nan) if diverged else to_phi(v)
    return task, dict(rmse=np.array(hist), at_hit=at_hit, last=last, diverged=diverged)


def _dispatch(job):
    kind, task = job
    return kind, {"eki": eki_task, "lm": lm_task, "grad": grad_task}[kind](task)


# --------------------------------------------------------------------------
# Run all experiments (resumable: finished runs are cached)
# --------------------------------------------------------------------------
def run_all(n_exp, n_proc, res, cache):
    seeds = range(n_exp)
    jobs = [("eki", (m, s)) for m in EKI_METHODS for s in seeds]
    jobs += [("lm", s) for s in seeds]
    for name in GRAD_METHODS:
        jobs += [("grad", (name, lr, k, s)) for lr in LR_GRID[name] for k in K_GRID
                 for s in seeds]
    for name in EXACT_METHODS:
        jobs += [("grad", (name, lr, EXACT, s)) for lr in LR_GRID[name] for s in seeds]
    jobs = [j for j in jobs if j[1] not in res[j[0]]]
    if not jobs:
        return res
    print(f"Running {len(jobs)} optimizer runs on {n_proc} processes ...", flush=True)
    random.Random(0).shuffle(jobs)
    t0 = t_save = time.time()
    with mp.Pool(n_proc) as pool:
        for i, (kind, (key, val)) in enumerate(pool.imap_unordered(_dispatch, jobs), 1):
            res[kind][key] = val
            if time.time() - t_save > 300:
                cache.write_bytes(pickle.dumps(res))
                t_save = time.time()
            if i % 200 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} runs done ({(time.time() - t0) / 60:.1f} min)",
                      flush=True)
    cache.write_bytes(pickle.dumps(res))
    return res


# --------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------
def _iters_to(hist, target):
    hit = np.nonzero(hist < target)[0]
    return (hit[0] + 1, True) if len(hit) else (MAX_ITER, False)


def _rank(d):
    """Sort key of the tuning rule: reliable settings first, then fewest runs."""
    ok = d["ok"].mean()
    return (ok < RELIABLE, -min(ok, RELIABLE), d["runs"].mean())


def _phi_err(phi):
    return np.sqrt(np.mean((phi - PHI_TRUE) ** 2, axis=-1))


def summarise_eki(res, n_exp):
    """Per method and target: optimal n_e and per-experiment cost."""
    out = {}
    for m in EKI_METHODS:
        runs = [res["eki"][(m, s)] for s in range(n_exp)]
        for t in TARGETS:
            best = None
            for j, ne in enumerate(NE_VALS[m]):
                hits = [_iters_to(r[j]["rmse"], t) for r in runs]
                iters = np.array([h[0] for h in hits], float)
                cand = dict(ne=int(ne), per_iter=int(ne), iters=iters, runs=iters * ne,
                            ok=np.array([h[1] for h in hits]), setting=f"ne={ne}",
                            hist=[r[j]["rmse"] for r in runs],
                            phi=np.array([r[j]["phi"] for r in runs]))
                if best is None or _rank(cand) < _rank(best):
                    best = cand
            out[(m, t)] = best
    return out


def summarise_grad(res, n_exp, names, ks):
    """Per optimizer and target: best (learning rate, k) and per-experiment cost."""
    out = {}
    for name in names:
        for t in TARGETS:
            best = None
            for lr in LR_GRID[name]:
                for k in ks:
                    runs = [res["grad"][(name, lr, k, s)] for s in range(n_exp)]
                    hits = [_iters_to(r["rmse"], t) for r in runs]
                    iters = np.array([h[0] for h in hits], float)
                    per_iter = EXACT_COST if k == EXACT else 2 * k
                    cand = dict(lr=lr, k=k, per_iter=per_iter, iters=iters,
                                runs=iters * per_iter, ok=np.array([h[1] for h in hits]),
                                setting=f"lr={lr:g} k={k}", hist=[r["rmse"] for r in runs],
                                diverged=np.array([r["diverged"] for r in runs]),
                                phi=np.array([r["at_hit"].get(t, r["last"]) for r in runs]))
                    if best is None or _rank(cand) < _rank(best):
                        best = cand
            out[(name, t)] = best
    return out


def write_table(eki, grad, exact, lm, n_exp):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    rows = [("method", "gradient", "target_rmse", "tuned_setting", "runs_per_iter",
             "mean_runs", "p05_runs", "p95_runs", "mean_iters", "success_pct",
             "median_forcing_rms_err")]

    def add(label, gradient, t, d):
        err = _phi_err(d["phi"])
        rows.append((label, gradient, t, d["setting"], d["per_iter"],
                     f"{d['runs'].mean():.0f}", f"{np.percentile(d['runs'], 5):.0f}",
                     f"{np.percentile(d['runs'], 95):.0f}", f"{d['iters'].mean():.1f}",
                     f"{100 * d['ok'].mean():.0f}",
                     f"{np.nanmedian(err):.2f}" if (t == 1.0 or label not in EKI_METHODS)
                     and np.isfinite(err).any() else "-"))

    for t in TARGETS:
        for m in EKI_METHODS:
            add(m, "ensemble", t, eki[(m, t)])
        for m in GRAD_METHODS:
            add(m, f"random-direction FD h={H_FD}", t, grad[(m, t)])
        for m in EXACT_METHODS:
            add(m, "exact (adjoint)", t, exact[(m, t)])
        lm_rmse = np.array([lm[s]["rmse"] for s in range(n_exp)])
        nfev = np.array([lm[s]["nfev"] for s in range(n_exp)], float)
        rows.append(("LM", "FD (scipy default step)", t, "-", "-", f"{nfev.mean():.0f}",
                     f"{np.percentile(nfev, 5):.0f}", f"{np.percentile(nfev, 95):.0f}", "-",
                     f"{100 * np.mean(lm_rmse < t):.0f}",
                     f"{np.median(_phi_err(np.array([lm[s]['phi'] for s in range(n_exp)]))):.2f}"))
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "fig6_summary.csv", "w", newline="") as fh:
        csv.writer(fh).writerows(rows)
    width = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]
    for r in rows:
        print("  ".join(str(c).ljust(w) for c, w in zip(r, width)))
    print(f"LM: mean RMSE {lm_rmse.mean():.2f}, mean relative move from start "
          f"{np.mean([lm[s]['moved'] for s in range(n_exp)]):.1e}")
    print(f"(table saved to {RESULTS / 'fig6_summary.csv'})")


# --------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------
def _median_history(d, grid):
    """Median over experiments of RMSE as a function of forward runs spent."""
    curves = np.full((len(d["hist"]), len(grid)), np.nan)
    for i, h in enumerate(d["hist"]):
        if len(h):
            idx = np.floor(grid / d["per_iter"]).astype(int) - 1
            ok = idx >= 0
            curves[i, ok] = h[np.minimum(idx[ok], len(h) - 1)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        med = np.nanmedian(curves, axis=0)
    med[np.isnan(curves).mean(0) > 0.5] = np.nan
    return med


def make_figure(res, eki, grad, exact, n_exp):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({
        "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "hatch.linewidth": 0.6, "hatch.color": "white",
        "legend.frameon": False,
    })
    lm = res["lm"]
    methods = (*EKI_METHODS, *GRAD_METHODS)
    stats = {**eki, **grad}
    is_grad = {m: m in GRAD_METHODS for m in methods}
    mark = {m: "D" if is_grad[m] else "o" for m in methods}

    fig = plt.figure(figsize=(13, 10.6))
    gs = fig.add_gridspec(5, 2, height_ratios=[1, 1, 1, 0.5, 2.7], width_ratios=[1, 1.05],
                          hspace=0.36, wspace=0.2, left=0.075, right=0.985,
                          top=0.875, bottom=0.07)
    ax_a, ax_b, ax_c = (fig.add_subplot(gs[i, 0]) for i in range(3))
    gs_d = gs[0:3, 1].subgridspec(2, 1, hspace=0.12)
    ax_d1, ax_d2 = fig.add_subplot(gs_d[0]), fig.add_subplot(gs_d[1])
    ax_e = fig.add_subplot(gs[4, 0])
    ax_f = fig.add_subplot(gs[4, 1])

    # ---- (a), (b): mean and 5th-95th percentile, log scale -----------------
    step = 0.1
    offs = (np.arange(len(methods)) - (len(methods) - 1) / 2) * step
    offs = offs + np.where(np.arange(len(methods)) >= len(EKI_METHODS), 0.03, -0.03)
    for ax, key, ylabel in ((ax_a, "runs", "Model runs"), (ax_b, "iters", "Iterations")):
        for j, m in enumerate(methods):
            for g, t in enumerate(TARGETS):
                d = stats[(m, t)]
                lo, hi = np.percentile(d[key], [5, 95])
                ax.plot([g + offs[j]] * 2, [lo, hi], color=COLORS[m], lw=1.6, zorder=2,
                        solid_capstyle="round")
                ax.scatter(g + offs[j], d[key].mean(), s=46, marker=mark[m], zorder=3,
                           color=COLORS[m], edgecolor="white", linewidth=1)
        ax.set_yscale("log")
        ax.set_xticks(range(len(TARGETS)), [f"{t:g}" for t in TARGETS])
        ax.set_xlim(-0.5, len(TARGETS) - 0.5)
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", length=0)
    # ---- (c): forward runs per iteration ------------------------------------
    bw = 0.1
    for j, m in enumerate(methods):
        for g, t in enumerate(TARGETS):
            ax_c.bar(g + offs[j], stats[(m, t)]["per_iter"], bw * 0.84, color=COLORS[m],
                     linewidth=0, hatch="////" if is_grad[m] else None, edgecolor="white")
    ax_c.set_xticks(range(len(TARGETS)), [f"{t:g}" for t in TARGETS])
    ax_c.set_xlim(-0.5, len(TARGETS) - 0.5)
    ax_c.set_ylabel("Runs per iteration")
    ax_c.set_xlabel("Target RMSE")
    ax_c.grid(axis="x", visible=False)
    ax_c.tick_params(axis="x", length=0)

    # ---- (d): forcing estimates of one experiment ---------------------------
    seed = 0
    xs = np.arange(NX)
    for ax, group in ((ax_d1, EKI_METHODS), (ax_d2, GRAD_METHODS)):
        if ax is ax_d2:
            ax.plot(xs, lm[seed]["phi"], color=COLORS["LM"], lw=1.2, alpha=0.8, zorder=1)
        for m in group:
            ax.plot(xs, stats[(m, 1.0)]["phi"][seed], color=COLORS[m], lw=1.7, zorder=2)
        ax.plot(xs, PHI_TRUE, color=INK, lw=1.6, ls=(0, (4, 3)), zorder=3)
        ax.set_ylabel(r"Forcing $\phi_l$")
        ax.set_xlim(0, NX - 1)
        ax.set_ylim(-1, 17.5)
    ax_d1.tick_params(labelbottom=False)
    ax_d2.set_xlabel(r"Grid index $l$")
    ax_d1.text(0.5, 0.04, "ensemble methods", transform=ax_d1.transAxes, ha="center",
               fontsize=9, color=MUTED)
    ax_d2.text(0.5, 0.04, "SGD-style optimizers, and LM (grey)", transform=ax_d2.transAxes,
               ha="center", fontsize=9, color=MUTED)

    # ---- (e): error of the estimated forcing, every experiment --------------
    rng = np.random.default_rng(0)
    rows = [*methods, "LM"]
    x_hi = 7.0
    for i, m in enumerate(rows):
        if m == "LM":
            err = _phi_err(np.array([lm[s]["phi"] for s in range(n_exp)]))
            ok = np.array([lm[s]["rmse"] < 1.0 for s in range(n_exp)])
        else:
            err, ok = _phi_err(stats[(m, 1.0)]["phi"]), stats[(m, 1.0)]["ok"]
        fin = np.isfinite(err)
        shown = np.clip(err, 0, x_hi - 0.1)
        yy = i + rng.uniform(-0.28, 0.28, size=len(err))
        ax_e.scatter(shown[fin & ok], yy[fin & ok], s=11, color=COLORS[m], alpha=0.75,
                     linewidth=0)
        ax_e.scatter(shown[fin & ~ok], yy[fin & ~ok], s=13, facecolor="none",
                     edgecolor=COLORS[m], linewidth=0.8)
        ax_e.text(x_hi + 0.05, i, f"{100 * ok.mean():.0f}%", va="center", ha="left",
                  fontsize=9)
    ax_e.set_yticks(range(len(rows)), rows)
    ax_e.set_ylim(len(rows) - 0.5, -0.5)
    ax_e.set_xlim(0, x_hi)
    ax_e.grid(axis="y", visible=False)
    ax_e.tick_params(axis="y", length=0, labelcolor=INK)
    ax_e.set_xlabel(r"RMS error of the estimated forcing over the 40 grid points")
    ax_e.text(x_hi + 0.05, -0.45, "reached", ha="left", va="center", fontsize=8,
              color=MUTED)

    # ---- (f): RMSE against forward runs spent -------------------------------
    grid = np.unique(np.round(np.logspace(0.5, np.log10(MAX_ITER * 2 * max(K_GRID)),
                                          400)))
    for m in methods:
        med = _median_history(stats[(m, 1.0)], grid)
        ax_f.plot(grid, med, color=COLORS[m], lw=2, ls="-" if not is_grad[m] else (0, (5, 1.5)),
                  zorder=3)
    ex = exact[("Adam", 1.0)]
    med = _median_history(ex, grid)
    ax_f.plot(grid, med, color=COLORS["Adam"], lw=1.4, ls=(0, (1, 1.5)), zorder=2)
    ax_f.text(40, np.nanmax(med) * 1.08, "Adam with the exact (adjoint) gradient",
              fontsize=8, color=INK, va="bottom", ha="left")
    nfev = np.median([lm[s]["nfev"] for s in range(n_exp)])
    lm_rmse = np.median([lm[s]["rmse"] for s in range(n_exp)])
    ax_f.scatter(nfev, lm_rmse, marker="X", s=90, color=COLORS["LM"], edgecolor="white",
                 linewidth=1.2, zorder=4)
    ax_f.text(nfev * 1.25, lm_rmse, "LM", fontsize=9, va="center")
    ax_f.axhline(1.0, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax_f.text(grid[0], 0.97, "target RMSE 1", fontsize=8, color=MUTED, va="top")
    ax_f.set_xscale("log")
    ax_f.set_yscale("log")
    ax_f.set_yticks([1, 2, 3, 5, 8, 12], ["1", "2", "3", "5", "8", "12"])
    ax_f.set_ylim(0.8, 17)
    ax_f.minorticks_off()
    ax_f.set_xlabel("Forward model runs spent")
    ax_f.set_ylabel("Median RMSE of current estimate")

    notes = {
        ax_a: ("(a)", f"mean of {n_exp} experiments; bars: 5th–95th percentile; "
                      "log scale"),
        ax_b: ("(b)", ""),
        ax_c: ("(c)", "ensemble methods: optimal $n_e$;  SGD-style: 2 runs for each of "
                      "the tuned $k$ random directions"),
        ax_d1: ("(d)", f"one experiment (seed {seed}), target RMSE 1; dashed: true forcing"),
        ax_e: ("(e)", f"{n_exp} experiments, target RMSE 1; filled = reached, open = not "
                      f"reached in {MAX_ITER} iterations"),
        ax_f: ("(f)", "solid: ensemble methods; dashed: SGD-style; each at its tuned "
                      "setting for RMSE 1"),
    }
    for ax, (tag, note) in notes.items():
        ax.text(0.0, 1.03, tag, transform=ax.transAxes, fontsize=11, fontweight="bold",
                va="bottom", ha="left")
        ax.text(0.055 if ax in (ax_a, ax_b, ax_c, ax_e) else 0.05, 1.035, note,
                transform=ax.transAxes, fontsize=8, color=MUTED, va="bottom", ha="left")

    handles = [Line2D([], [], marker=mark[m], ls="-" if not is_grad[m] else (0, (5, 1.5)),
                      lw=2, ms=7, color=COLORS[m], markeredgecolor="white", label=m)
               for m in methods]
    handles.append(Line2D([], [], marker="X", ls="none", ms=9, color=COLORS["LM"],
                          markeredgecolor="white", label="LM"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), fontsize=10,
               bbox_to_anchor=(0.5, 0.95), columnspacing=1.6, handlelength=2.6)
    fig.suptitle("Lorenz-96 grid-based forcing race, 40 unknowns (Gjini et al. 2026, "
                 "Fig. 6) with SGD-style optimizers added", fontsize=13,
                 fontweight="bold", y=0.985)
    fig.text(0.5, 0.957, "Ensemble methods: round markers, solid lines.  SGD-style "
             "optimizers (random-direction finite-difference gradients): diamonds, "
             "dashed lines, hatched bars.", ha="center", fontsize=9, color=MUTED)
    fig.savefig(FIGURE, dpi=170, facecolor="white")
    print(f"Figure written to {FIGURE}")


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--replot", action="store_true", help="only redraw from the cache")
    ap.add_argument("--force", action="store_true", help="ignore the cache, rerun all")
    ap.add_argument("--n-exp", type=int, default=100, help="number of experiments")
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    cache = RESULTS / "fig6_raw_runs.pkl"
    res = {"eki": {}, "lm": {}, "grad": {}}
    if cache.exists() and not a.force:
        res = pickle.loads(cache.read_bytes())
    if not a.replot:
        res = run_all(a.n_exp, a.procs, res, cache)
    eki = summarise_eki(res, a.n_exp)
    grad = summarise_grad(res, a.n_exp, GRAD_METHODS, K_GRID)
    exact = summarise_grad(res, a.n_exp, EXACT_METHODS, (EXACT,))
    write_table(eki, grad, exact, res["lm"], a.n_exp)
    make_figure(res, eki, grad, exact, a.n_exp)


if __name__ == "__main__":
    main()
