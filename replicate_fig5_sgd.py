#!/usr/bin/env python
"""
Replicate Figure 5 of Gjini et al. (2026), "The Ensemble Kalman Inversion Race"
(JAMES, doi:10.1029/2025MS005629), and add SGD-style optimizers to the race.

Test problem (Section 4.2 of the paper): estimate the constant forcing phi of a
40-variable Lorenz-96 model from 80 noisy time-averaged statistics (means and
standard deviations over a 10-time-unit window). Truth is phi = 8.

The forward model, the data, and the TEKI / ETKI / UKI / IEKF implementations are
used unmodified from the authors' Zenodo archive
(https://zenodo.org/records/20187444, rgjini/the-eki-race v0.1.1). The experiment
loops follow main/run_l96_const_f_exp.py from that archive.

Added here: plain SGD, SGD with momentum, Adam and AdamW. They minimise the same
regularised loss (Eq. 2 of the paper) in the same whitened coordinate
v = (phi - 10) / 4, start from one prior draw (like Levenberg-Marquardt in the
paper) and stop on the same accuracy-based criterion (RMSE below target).

The forward model is a noisy black box, so "the gradient" has to be chosen:
  * central finite difference with half-width h (2 forward runs per iteration,
    fresh initial-condition noise in each run); a wide stencil smooths the loss;
  * the exact gradient of the sampled loss from a tangent-linear model, which is
    what backpropagation through the 1400-step rollout would return.
Panels (a)-(e) use the wide stencil; panel (f) sweeps the stencil width and
includes the exact gradient. Panel (f) also shows a control in which Adam and
AdamW are fed pure noise instead of a gradient: because every method stops as
soon as one noisy RMSE check passes, a random walk through the basin "succeeds"
fairly often, and that is the baseline a gradient has to beat.

Cost accounting follows the paper's code: the single forward run used each
iteration to check the RMSE of the current estimate is not counted, for any
method.

Usage:
    python replicate_fig5_sgd.py            # run what is not cached yet (about 4 min
                                            # from scratch on 14 cores), then plot
    python replicate_fig5_sgd.py --replot   # only redraw the figure from the cache
    python replicate_fig5_sgd.py --force    # ignore the cache and rerun everything
"""
import argparse
import contextlib
import csv
import io
import multiprocessing as mp
import os
import pickle
import random
import sys
import time
import urllib.request
import warnings
import zipfile
from pathlib import Path

import numpy as np
from numba import njit
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
CODE = HERE / "the-eki-race" / "main"
ZENODO_ZIP = ("https://zenodo.org/api/records/20187444/files/rgjini/"
              "the-eki-race-v0.1.1.zip/content")
NEEDED = ("main/EnsembleKalmanAlgorithms.py", "main/l96/L96_const_model.py",
          "main/l96/const/data/", "main/l96/mL96_model.py", "main/l96/mp/data/")


def fetch_code():
    """Download the pieces of the Zenodo archive this script uses, if missing."""
    if all((CODE.parent / n).exists() for n in NEEDED):
        return
    print("Downloading the-eki-race v0.1.1 from Zenodo ...")
    blob = urllib.request.urlopen(ZENODO_ZIP, timeout=120).read()
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        for name in zf.namelist():
            rel = name.split("/", 1)[1] if "/" in name else ""
            if rel.startswith(NEEDED) and not name.endswith("/"):
                out = HERE / "the-eki-race" / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(zf.read(name))


fetch_code()
sys.path.insert(0, str(CODE))
import EnsembleKalmanAlgorithms as EKA  # noqa: E402  (Gjini et al. code)
import l96.L96_const_model as gl96  # noqa: E402  (Gjini et al. code)

# --------------------------------------------------------------------------
# Problem setup, as in run_l96_const_f_exp.model_setup_stats()
# --------------------------------------------------------------------------
DATA = CODE / "l96" / "const" / "data"
DT, T_SIM, SPINUP = 0.01, 14, 4
X0 = np.loadtxt(DATA / "x0.txt", delimiter=",")
IC_COV_SQRT = np.loadtxt(DATA / "ic_cov_sqrt.txt", delimiter=",")
MU = np.array([np.loadtxt(DATA / "mu.txt", delimiter=",")])      # prior mean, 10
B = np.array([np.loadtxt(DATA / "B.txt", delimiter=",")])        # prior variance, 16
R = np.loadtxt(DATA / "R.txt", delimiter=",")
Y = np.loadtxt(DATA / "y.txt", delimiter=",")
ARGS = (X0, DT, T_SIM, IC_COV_SQRT)
R_SQRT_INV = EKA.matrix_inv_sqrt(R)
B_SQRT = EKA.matrix_sqrt(B)                                      # 4
N_Y = len(Y)
PHI_TRUE = 8.0

# --------------------------------------------------------------------------
# Experiment configuration
# --------------------------------------------------------------------------
N_EXP = 100                       # random experiments (seeds 0..99)
TARGETS = (1.0, 1.1, 1.2)         # target RMSEs
MAX_ITER = 100                    # as in the paper's code for this problem
NE_VALS = np.arange(2, 30, 2)     # ensemble sizes searched for TEKI/ETKI/IEKF
EKI_METHODS = ("TEKI", "ETKI", "UKI", "IEKF")

GRAD_METHODS = ("SGD", "SGD+mom", "Adam", "AdamW")
MOMENTUM = 0.9
ADAM_BETAS, ADAM_EPS = (0.9, 0.999), 1e-8
WEIGHT_DECAY = 1.0                # AdamW: decoupled decay toward the prior mean;
                                  # 1.0 is the prior precision in whitened units
# Learning rates (whitened units) searched per optimizer; the best one is picked
# by the paper's criterion for ensemble size: fewest forward runs on average.
LR_GRID = {
    "SGD": (1e-4, 2e-4, 4e-4, 6e-4, 8e-4, 1e-3, 1.3e-3, 1.6e-3),
    "SGD+mom": (1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 4e-4, 8e-4),
    "Adam": (0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6),
    "AdamW": (0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6),
}
H_MAIN = 0.5                      # FD half-width in phi units for panels (a)-(e)
H_SWEEP = (1e-6, 1e-3, 1e-2, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0)   # panel (f)
EXACT = "exact"                   # tangent-linear gradient
NOISE = "noise"                   # control: random draws in place of a gradient
NOISE_SCALE = 1e8                 # as large as typical exact gradients, so the prior
                                  # term is negligible, as it is for those
NOISE_METHODS = ("Adam", "AdamW") # (Adam's step does not depend on gradient scale)
V_BOUND = 25.0                    # |v| beyond this (phi outside [-90, 110]) = diverged

RESULTS = HERE / "results"
FIGURE = HERE / "fig5_replication_with_sgd.png"


# --------------------------------------------------------------------------
# Loss, RMSE and gradients
# --------------------------------------------------------------------------
def to_phi(v):
    return B_SQRT * v + MU


def misfit(v):
    """Data misfit 0.5*||R^-1/2 (G(phi) - y)||^2 from one noisy forward run."""
    r = R_SQRT_INV @ (gl96.G(to_phi(v), *ARGS) - Y)
    return 0.5 * r @ r


def rmse(v):
    """Eq. 36 of the paper, from one noisy forward run."""
    return np.linalg.norm(R_SQRT_INV @ (Y - gl96.G(to_phi(v), *ARGS))) / np.sqrt(N_Y)


@njit
def _l96(phi, x):
    n = len(x)
    out = np.zeros(n)
    for k in range(n):
        out[k] = -x[k] + (x[(k + 1) % n] - x[k - 2]) * x[k - 1] + phi
    return out


@njit
def _l96_tangent(x, dx):
    """d/dphi of the L96 right-hand side along the sensitivity dx = dz/dphi."""
    n = len(x)
    out = np.zeros(n)
    for k in range(n):
        out[k] = (-dx[k] + (dx[(k + 1) % n] - dx[k - 2]) * x[k - 1]
                  + (x[(k + 1) % n] - x[k - 2]) * dx[k - 1] + 1.0)
    return out


@njit
def _rk4_tangent(phi, x0, dt, T):
    """RK4 trajectory and its exact derivative with respect to the forcing."""
    n = int(T / dt) + 1
    X = np.empty((n, len(x0)))
    D = np.empty((n, len(x0)))
    X[0] = x0
    D[0] = 0.0
    for i in range(n - 1):
        x, d = X[i], D[i]
        k1 = _l96(phi, x)
        d1 = _l96_tangent(x, d)
        x2 = x + 0.5 * dt * k1
        k2 = _l96(phi, x2)
        d2 = _l96_tangent(x2, d + 0.5 * dt * d1)
        x3 = x + 0.5 * dt * k2
        k3 = _l96(phi, x3)
        d3 = _l96_tangent(x3, d + 0.5 * dt * d2)
        x4 = x + dt * k3
        k4 = _l96(phi, x4)
        d4 = _l96_tangent(x4, d + dt * d3)
        X[i + 1] = x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        D[i + 1] = d + dt / 6.0 * (d1 + 2 * d2 + 2 * d3 + d4)
    return X, D


def misfit_grad_exact(v):
    """Exact d(misfit)/dv for one noise draw (same forward model as gl96.G)."""
    x_init = X0 + IC_COV_SQRT @ np.random.normal(0, 1, size=len(X0))
    X, D = _rk4_tangent(float(to_phi(v)[0]), x_init, DT, T_SIM)
    X, D = X[int(SPINUP / DT):], D[int(SPINUP / DT):]
    mean, std = X.mean(0), X.std(0, ddof=1)
    dmean = D.mean(0)
    dstd = ((X - mean) * (D - dmean)).sum(0) / (len(X) - 1) / std
    r = R_SQRT_INV @ (np.concatenate((mean, std)) - Y)
    return np.atleast_1d(r @ (R_SQRT_INV @ np.concatenate((dmean, dstd))) * B_SQRT[0])


def misfit_grad(v, h):
    """Gradient of the data misfit with respect to v (h is in phi units)."""
    if h == EXACT:
        return misfit_grad_exact(v)
    if h == NOISE:
        return np.random.normal(0, NOISE_SCALE, size=1)
    hv = h / B_SQRT[0]
    return np.atleast_1d((misfit(v + hv) - misfit(v - hv)) / (2 * hv))


# --------------------------------------------------------------------------
# SGD-style optimizers (same update rules as torch.optim)
# --------------------------------------------------------------------------
class Optimizer:
    """SGD, SGD with momentum, Adam (coupled L2 prior) and AdamW (decoupled)."""

    def __init__(self, name, lr, weight_decay=WEIGHT_DECAY):
        self.name, self.lr, self.wd, self.t = name, lr, weight_decay, 0
        self.buf = self.m = self.s = 0.0

    def step(self, v, g_misfit):
        self.t += 1
        if self.name == "AdamW":
            g = g_misfit                           # prior handled as weight decay
            v = v - self.lr * self.wd * v
        else:
            g = g_misfit + v                       # gradient of the prior term 0.5*v^2
        if self.name == "SGD":
            return v - self.lr * g
        if self.name == "SGD+mom":
            self.buf = MOMENTUM * self.buf + g
            return v - self.lr * self.buf
        b1, b2 = ADAM_BETAS
        self.m = b1 * self.m + (1 - b1) * g
        self.s = b2 * self.s + (1 - b2) * g * g
        m_hat = self.m / (1 - b1 ** self.t)
        s_hat = self.s / (1 - b2 ** self.t)
        return v - self.lr * m_hat / (np.sqrt(s_hat) + ADAM_EPS)


# --------------------------------------------------------------------------
# Worker tasks
# --------------------------------------------------------------------------
def eki_task(task):
    """One experiment of an ensemble method, looping over ensemble sizes exactly
    like run_teki / run_etki / run_iekf / run_uki in the Zenodo archive."""
    method, target, seed = task
    np.random.seed(seed)
    kw = dict(min_rmse=target, method="rmse", tol_x=1e-4, tol_f=1e-4, max_iter=MAX_ITER)
    out = []                                       # (n_e, forward runs, reached, phi)
    with contextlib.redirect_stdout(io.StringIO()), np.errstate(all="ignore"):
        if method == "UKI":
            u, f, ex = EKA.UKI(gl96.G, ARGS, Y, R, MU, B, **kw)
            return task, [(3, f, ex == 1, float(u[0, 0]))]
        fn = {"TEKI": EKA.TEKI, "ETKI": EKA.ETKI, "IEKF": EKA.IEKF}[method]
        for ne in NE_VALS:
            u0 = np.random.normal(0, 1, size=(1, ne))
            try:
                u, f, ex = fn(gl96.G, u0, ARGS, Y, R, MU, B, **kw)
                out.append((int(ne), f, ex == 1, float(np.mean(u))))
            except (np.linalg.LinAlgError, ValueError):
                out.append((int(ne), MAX_ITER * int(ne), False, np.nan))
    return task, out


def lm_task(seed):
    """Levenberg-Marquardt with finite differences, as run_lmfd in the archive."""
    np.random.seed(seed)
    u = np.random.normal(0, 1, size=1)
    sol = least_squares(gl96.r, u, args=(*ARGS, Y, R_SQRT_INV, MU, B_SQRT),
                        method="lm", xtol=1e-8, ftol=1e-8)
    return seed, dict(phi0=float(to_phi(u)[0]), phi=float(to_phi(sol.x)[0]),
                      nfev=sol.nfev, rmse=float(rmse(sol.x)))


def grad_task(task):
    """One experiment of an SGD-style optimizer. Runs until the strictest target
    is met; laxer targets are read off the same trajectory (identical to a rerun
    with the same seed, since the iteration does not depend on the target)."""
    name, lr, h, seed = task
    np.random.seed(seed)
    v = np.random.normal(0, 1, size=1)             # one prior draw, as for LM
    opt = Optimizer(name, lr)
    phis, rmses, diverged = [float(to_phi(v)[0])], [], False
    with np.errstate(all="ignore"):
        for _ in range(MAX_ITER):
            v = opt.step(v, misfit_grad(v, h))
            if not np.isfinite(v[0]) or abs(v[0]) > V_BOUND:
                diverged = True
                break
            phis.append(float(to_phi(v)[0]))
            rmses.append(float(rmse(v)))
            if rmses[-1] < min(TARGETS):
                break
    return task, dict(phi=np.array(phis), rmse=np.array(rmses), diverged=diverged)


def loss_curve(seed, phis):
    """One realisation of the noisy loss (Eq. 2) along phi."""
    np.random.seed(seed)
    return np.array([misfit((p - MU) / B_SQRT) + 0.5 * ((p - MU[0]) / B_SQRT[0]) ** 2
                     for p in phis]).ravel()


def _dispatch(job):
    kind, task = job
    return kind, {"eki": eki_task, "lm": lm_task, "grad": grad_task}[kind](task)


# --------------------------------------------------------------------------
# Run all experiments
# --------------------------------------------------------------------------
def run_all(n_proc, res):
    seeds = range(N_EXP)
    jobs = [("eki", (m, t, s)) for m in EKI_METHODS for t in TARGETS for s in seeds]
    jobs += [("lm", s) for s in seeds]
    for name in GRAD_METHODS:
        for h in (*H_SWEEP, EXACT):
            jobs += [("grad", (name, lr, h, s)) for lr in LR_GRID[name] for s in seeds]
    for name in NOISE_METHODS:
        jobs += [("grad", (name, lr, NOISE, s)) for lr in LR_GRID[name] for s in seeds]
    jobs = [j for j in jobs if j[1] not in res[j[0]]]
    if not jobs:
        return res
    print(f"Running {len(jobs)} optimizer runs on {n_proc} processes ...")
    random.Random(0).shuffle(jobs)                 # mix long and short jobs
    t0 = time.time()
    with mp.Pool(n_proc) as pool:
        for i, (kind, (key, val)) in enumerate(pool.imap_unordered(_dispatch, jobs, 8), 1):
            res[kind][key] = val
            if i % 2000 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} runs done ({time.time() - t0:.0f} s)", flush=True)
    return res


# --------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------
def summarise_eki(res):
    """For each method and target: optimal n_e and per-experiment runs/iterations."""
    out = {}
    for m in EKI_METHODS:
        for t in TARGETS:
            per_seed = [res["eki"][(m, t, s)] for s in range(N_EXP)]
            nes = [r[0] for r in per_seed[0]]
            runs = np.array([[r[1] for r in rows] for rows in per_seed], float)
            ok = np.array([[r[2] for r in rows] for rows in per_seed], bool)
            phi = np.array([[r[3] for r in rows] for rows in per_seed], float)
            j = int(np.argmin(runs.mean(0)))
            out[(m, t)] = dict(ne=nes[j], per_iter=nes[j], runs=runs[:, j],
                               iters=runs[:, j] / nes[j], ok=ok[:, j], phi=phi[:, j],
                               mean_runs_by_ne=dict(zip(nes, runs.mean(0))))
    return out


def _first_hit(run, target):
    """(iterations used, reached?, estimate) for one trajectory and target."""
    hit = np.nonzero(run["rmse"] < target)[0]
    if len(hit):
        k = hit[0] + 1
        return k, True, run["phi"][k]
    return MAX_ITER, False, (np.nan if run["diverged"] else run["phi"][-1])


def summarise_grad(res, h):
    """For each optimizer and target at stencil h: best learning rate and stats."""
    out = {}
    per_iter = 2                                   # 2 forward runs (or 1 tangent run)
    for name in (NOISE_METHODS if h == NOISE else GRAD_METHODS):
        for t in TARGETS:
            best = None
            for lr in LR_GRID[name]:
                hits = [_first_hit(res["grad"][(name, lr, h, s)], t) for s in range(N_EXP)]
                iters = np.array([x[0] for x in hits], float)
                cand = dict(lr=lr, per_iter=per_iter, iters=iters, runs=per_iter * iters,
                            ok=np.array([x[1] for x in hits]),
                            phi=np.array([x[2] for x in hits], float),
                            diverged=np.array([res["grad"][(name, lr, h, s)]["diverged"]
                                               for s in range(N_EXP)]))
                if best is None or cand["runs"].mean() < best["runs"].mean():
                    best = cand
            out[(name, t)] = best
    return out


def write_table(eki, grad, lm, sweep):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    rows = [("method", "gradient", "target_rmse", "tuned_setting", "runs_per_iter",
             "mean_runs", "p05_runs", "p95_runs", "mean_iters", "success_pct",
             "median_phi", "mean_abs_err_phi")]

    def add(label, gradient, t, setting, d):
        if not np.isfinite(d["phi"]).any():        # every run diverged
            d = {**d, "phi": np.full(1, np.nan)}
        rows.append((label, gradient, t, setting, d["per_iter"], f"{d['runs'].mean():.1f}",
                     f"{np.percentile(d['runs'], 5):.0f}", f"{np.percentile(d['runs'], 95):.0f}",
                     f"{d['iters'].mean():.2f}", f"{100 * d['ok'].mean():.0f}",
                     f"{np.nanmedian(d['phi']):.2f}",
                     f"{np.nanmean(np.abs(d['phi'] - PHI_TRUE)):.2f}"))

    for t in TARGETS:
        for m in EKI_METHODS:
            add(m, "ensemble", t, f"ne={eki[(m, t)]['ne']}", eki[(m, t)])
        for m in GRAD_METHODS:
            add(m, f"FD h={H_MAIN}", t, f"lr={grad[(m, t)]['lr']:g}", grad[(m, t)])
    for h, g in sweep.items():
        if h == H_MAIN:
            continue
        label = {EXACT: "exact (tangent-linear)", NOISE: "none (noise control)"}.get(h)
        for (m, t), d in g.items():
            add(m, label or f"FD h={h:g}", t, f"lr={d['lr']:g}", d)
    lm_rmse = np.array([lm[s]["rmse"] for s in range(N_EXP)])
    lm_phi = np.array([lm[s]["phi"] for s in range(N_EXP)])
    lm_nfev = np.array([lm[s]["nfev"] for s in range(N_EXP)], float)
    for t in TARGETS:
        rows.append(("LM", "FD (scipy default step)", t, "-", "-", f"{lm_nfev.mean():.1f}",
                     f"{np.percentile(lm_nfev, 5):.0f}", f"{np.percentile(lm_nfev, 95):.0f}", "-",
                     f"{100 * np.mean(lm_rmse < t):.0f}", f"{np.median(lm_phi):.2f}",
                     f"{np.mean(np.abs(lm_phi - PHI_TRUE)):.2f}"))
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "summary.csv", "w", newline="") as fh:
        csv.writer(fh).writerows(rows)
    n_main = 1 + len(TARGETS) * (len(EKI_METHODS) + len(GRAD_METHODS))
    width = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]
    for r in rows[:n_main] + rows[-len(TARGETS):]:
        print("  ".join(str(c).ljust(w) for c, w in zip(r, width)))
    print(f"(full table incl. gradient sweep: {RESULTS / 'summary.csv'})")


# --------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------
COLORS = {"TEKI": "#257de0", "ETKI": "#f47230", "UKI": "#00b894", "IEKF": "#f2a600",
          "SGD": "#ee7fac", "SGD+mom": "#008a17", "Adam": "#6a4ce2", "AdamW": "#ec4647",
          "LM": "#4d4d4d"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def pick_demo_seed(eki, grad, lm):
    """Panel (d) shows one experiment. Like the paper's example, take the first
    one where LM ends inside the plotted window without reaching RMSE 1.2."""
    for s in range(N_EXP):
        ests = [eki[(m, 1.0)]["phi"][s] for m in EKI_METHODS]
        ests += [grad[(m, 1.0)]["phi"][s] for m in GRAD_METHODS]
        if (6.7 < lm[s]["phi"] < 9.3 and lm[s]["rmse"] > 1.2
                and abs(lm[s]["phi"] - PHI_TRUE) > 0.5
                and all(np.isfinite(e) and 6.7 < e < 9.3 for e in ests)):
            return s
    return 0


def make_figure(res, eki, grad, sweep):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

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

    fig = plt.figure(figsize=(13, 10.4))
    gs = fig.add_gridspec(5, 2, height_ratios=[1, 1, 1, 0.5, 2.6], width_ratios=[1, 1.05],
                          hspace=0.36, wspace=0.2, left=0.075, right=0.985,
                          top=0.875, bottom=0.075)
    ax_a, ax_b, ax_c = (fig.add_subplot(gs[i, 0]) for i in range(3))
    ax_d = fig.add_subplot(gs[0:3, 1])
    ax_e = fig.add_subplot(gs[4, 0])
    ax_f = fig.add_subplot(gs[4, 1])

    # ---- (a)-(c): bars, grouped by target RMSE ------------------------------
    bw = 0.105
    offs = (np.arange(len(methods)) - (len(methods) - 1) / 2) * bw
    offs = offs + np.where(np.arange(len(methods)) >= len(EKI_METHODS), 0.03, -0.03)
    panels = ((ax_a, "runs", "Model runs"), (ax_b, "iters", "Iterations"),
              (ax_c, "per_iter", "Runs per iteration"))
    for ax, key, ylabel in panels:
        top = 0.0
        for j, m in enumerate(methods):
            for g, t in enumerate(TARGETS):
                d = stats[(m, t)]
                val = np.mean(d[key])
                ax.bar(g + offs[j], val, bw * 0.84, color=COLORS[m], linewidth=0,
                       hatch="////" if is_grad[m] else None, edgecolor="white")
                top = max(top, val)
                if key != "per_iter":
                    lo, hi = np.percentile(d[key], [5, 95])
                    ax.plot([g + offs[j]] * 2, [lo, hi], color=INK, lw=0.9, zorder=3)
                    for e in (lo, hi):
                        ax.plot([g + offs[j] - 0.02, g + offs[j] + 0.02], [e, e],
                                color=INK, lw=0.9, zorder=3)
        ax.set_xticks(range(len(TARGETS)), [f"{t:g}" for t in TARGETS])
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)
        ax.tick_params(length=0)
        if key != "per_iter":
            ax.set_ylim(0, top * 1.9)              # truncated, as in the paper
    ax_c.set_xlabel("Target RMSE")
    ax_c.set_yticks([0, 2, 4, 6])

    # ---- (d): one realisation of the loss and the estimates -----------------
    seed = pick_demo_seed(eki, grad, lm)
    phis = np.arange(6.5, 9.5, 0.01)
    ax_d.plot(phis, loss_curve(10_000 + seed, phis), color="#8c8c8c", lw=0.9, zorder=1)
    np.random.seed(20_000 + seed)
    pts = [(m, stats[(m, 1.0)]["phi"][seed]) for m in methods] + [("LM", lm[seed]["phi"])]
    for m, p in pts:
        v = (np.array([p]) - MU) / B_SQRT
        ax_d.scatter(p, misfit(v) + 0.5 * v[0] ** 2, s=120, color=COLORS[m], zorder=4,
                     marker="X" if m == "LM" else ("D" if is_grad.get(m) else "o"),
                     edgecolor="white", linewidth=1.5)
    ax_d.axvline(PHI_TRUE, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=0)
    ax_d.text(PHI_TRUE + 0.02, 0.985, "truth", transform=ax_d.get_xaxis_transform(),
              fontsize=8, color=MUTED, va="top")
    ax_d.set_xlabel(r"Forcing $\phi$")
    ax_d.set_ylabel("Loss function")

    # ---- (e): where does every experiment end up? ---------------------------
    rng = np.random.default_rng(0)
    rows = [*methods, "LM"]
    for i, m in enumerate(rows):
        est = (np.array([lm[s]["phi"] for s in range(N_EXP)]) if m == "LM"
               else stats[(m, 1.0)]["phi"])
        ok = (np.array([lm[s]["rmse"] < 1.0 for s in range(N_EXP)]) if m == "LM"
              else stats[(m, 1.0)]["ok"])
        shown = np.clip(est, 1.0, 19.0)            # beyond the axis: drawn at its edge
        yy = i + rng.uniform(-0.28, 0.28, size=len(est))
        fin = np.isfinite(est)
        ax_e.scatter(shown[fin & ok], yy[fin & ok], s=11, color=COLORS[m], alpha=0.75,
                     linewidth=0)
        ax_e.scatter(shown[fin & ~ok], yy[fin & ~ok], s=13, facecolor="none",
                     edgecolor=COLORS[m], linewidth=0.8)
        ax_e.text(19.6, i, f"{100 * ok.mean():.0f}%", va="center", ha="left", fontsize=9)
    ax_e.axvline(PHI_TRUE, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=0)
    ax_e.set_yticks(range(len(rows)), rows)
    ax_e.set_ylim(len(rows) - 0.5, -0.5)
    ax_e.set_xlim(0.5, 19.5)
    ax_e.grid(axis="y", visible=False)
    ax_e.tick_params(axis="y", length=0, labelcolor=INK)
    ax_e.set_xlabel(r"Final estimate of $\phi$")
    ax_e.text(19.6, -0.45, "reached", ha="left", va="center", fontsize=8, color=MUTED)

    # ---- (f): success rate against the gradient stencil ---------------------
    hs = [h for h in H_SWEEP]
    xs = np.arange(len(hs))
    x_exact, x_noise = -1.5, -3.0
    marks = {"SGD": "o", "SGD+mom": "s", "Adam": "D", "AdamW": "^"}
    for m in GRAD_METHODS:
        rate = [100 * sweep[h][(m, 1.2)]["ok"].mean() for h in hs]
        ax_f.plot(xs, rate, color=COLORS[m], lw=2, marker=marks[m], ms=6.5,
                  markeredgecolor="white", markeredgewidth=1, label=m, zorder=3)
        ax_f.plot([x_exact], [100 * sweep[EXACT][(m, 1.2)]["ok"].mean()], color=COLORS[m],
                  marker=marks[m], ms=6.5, markeredgecolor="white", markeredgewidth=1,
                  zorder=3, ls="none")
        if m in NOISE_METHODS:
            ax_f.plot([x_noise], [100 * sweep[NOISE][(m, 1.2)]["ok"].mean()], ls="none",
                      marker=marks[m], ms=6.5, markerfacecolor="white", zorder=3,
                      markeredgecolor=COLORS[m], markeredgewidth=1.5)
    lm_rate = 100 * np.mean([lm[s]["rmse"] < 1.2 for s in range(N_EXP)])
    ax_f.axhline(lm_rate, color=COLORS["LM"], lw=1.2, ls=(0, (4, 3)), zorder=2)
    ax_f.text(xs[-1] + 0.3, lm_rate + 2, "LM", color=INK, fontsize=9, ha="right", va="bottom")
    ax_f.axvline(-0.75, color=GRID, lw=1)
    ax_f.set_xticks([x_noise, x_exact, *xs],
                    ["noise\n(control)", "exact\n(tangent-\nlinear)", *[f"{h:g}" for h in hs]])
    ax_f.set_xlim(-3.8, xs[-1] + 0.4)
    ax_f.set_ylim(-3, 105)
    ax_f.set_xlabel(r"Gradient source: none, exact, or finite difference of half-width $h$ "
                    r"(units of $\phi$)")
    ax_f.set_ylabel("Experiments reaching RMSE 1.2 (%)")
    ax_f.legend(loc="center", bbox_to_anchor=(0.66, 0.4), fontsize=9, handlelength=1.8)
    ax_f.annotate(f"panels (a)–(e)\nuse h = {H_MAIN:g}", xy=(hs.index(H_MAIN), 97),
                  xytext=(hs.index(H_MAIN) + 0.5, 72), ha="center", fontsize=8, color=MUTED,
                  arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))

    notes = {
        ax_a: ("(a)", "mean of 100 experiments; whiskers: 5th–95th percentile (y-axis truncated)"),
        ax_b: ("(b)", ""),
        ax_c: ("(c)", "ensemble methods: optimal $n_e$;  SGD-style: 2 runs per "
                      "finite-difference gradient"),
        ax_d: ("(d)", f"one experiment (seed {seed}), target RMSE 1; markers: final "
                      "estimates at a fresh loss sample"),
        ax_e: ("(e)", "100 experiments, target RMSE 1; filled = reached, open = not "
                      "reached in 100 iterations"),
        ax_f: ("(f)", "which gradient? open markers: Adam/AdamW fed pure noise "
                      "(random-walk baseline)"),
    }
    for ax, (tag, note) in notes.items():
        ax.text(0.0, 1.03, tag, transform=ax.transAxes, fontsize=11, fontweight="bold",
                va="bottom", ha="left")
        ax.text(0.055 if ax in (ax_a, ax_b, ax_c, ax_e) else 0.05, 1.035, note,
                transform=ax.transAxes, fontsize=8, color=MUTED, va="bottom", ha="left")

    handles = [Patch(facecolor=COLORS[m], edgecolor="white", linewidth=0,
                     hatch="////" if is_grad[m] else None, label=m) for m in methods]
    handles.append(Line2D([], [], marker="X", ls="none", ms=9, color=COLORS["LM"],
                          markeredgecolor="white", label="LM"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), fontsize=10,
               bbox_to_anchor=(0.5, 0.95), columnspacing=1.6, handlelength=1.6)
    fig.suptitle("Lorenz-96 constant-forcing race (Gjini et al. 2026, Fig. 5) with "
                 "SGD-style optimizers added", fontsize=13, fontweight="bold", y=0.985)
    fig.text(0.5, 0.957, "Ensemble methods: solid bars, round markers.  SGD-style "
             "optimizers (finite-difference gradients): hatched bars, diamond markers.",
             ha="center", fontsize=9, color=MUTED)
    fig.savefig(FIGURE, dpi=170, facecolor="white")
    print(f"Figure written to {FIGURE}")


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--replot", action="store_true", help="only redraw from the cache")
    ap.add_argument("--force", action="store_true", help="ignore the cache, rerun all")
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    cache = RESULTS / "raw_runs.pkl"
    res = {"eki": {}, "lm": {}, "grad": {}}
    if cache.exists() and not a.force:
        res = pickle.loads(cache.read_bytes())
    if not a.replot:
        res = run_all(a.procs, res)
        RESULTS.mkdir(exist_ok=True)
        cache.write_bytes(pickle.dumps(res))
    eki = summarise_eki(res)
    sweep = {h: summarise_grad(res, h) for h in (*H_SWEEP, EXACT, NOISE)}
    grad = sweep[H_MAIN]
    write_table(eki, grad, res["lm"], sweep)
    make_figure(res, eki, grad, sweep)


if __name__ == "__main__":
    main()
