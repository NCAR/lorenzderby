#!/usr/bin/env python
"""
Least-squares shadowing (LSS) gradients on the Gjini et al. (2026) Lorenz-96
problems.

The ordinary tangent/adjoint ("backpropagation") gradient of a long-time
statistic of a chaotic model grows exponentially with the averaging time and is
useless (replicate_fig5_sgd.py, replicate_fig6_sgd.py). LSS (Wang, Hu and
Blonigan, J. Comput. Phys. 2014) replaces the initial-value tangent problem
with a least-squares problem: among all tangent solutions along the trajectory
it picks the one that stays bounded, the "shadowing direction",

    minimise  sum_i |v_i|^2 + alpha^2 sum_i eta_i^2
    subject to (v_{i+1} - v_i)/dt = A_i (v_i + v_{i+1})/2 + df/dp + eta_i f_i,

where A_i is the model Jacobian at the midpoint of step i and eta is a time
dilation. The sensitivity of a time average <J> is then
<dJ/dx . v + eta (J - <J>)>. Here the constraint system is solved through its
Schur complement, a block-tridiagonal matrix factorised with a banded Cholesky.
One factorisation gives either the whole Jacobian of the statistics (one
back-substitution per parameter, "tangent") or the gradient of the misfit (one
back-substitution, "adjoint").

LSS assumes the flow is chaotic everywhere (uniformly hyperbolic). Where part
of the grid is forced too weakly to be chaotic the shadowing direction is not
well defined and the gradient is unreliable; verify() tests such a point.

Every iteration runs the model once at the current estimate. That run gives the
statistics, hence the RMSE (Eq. 36), and its trajectory after spin-up is the one
LSS is applied to. So forward runs = iterations, but each LSS solve also costs
computing time, which is measured and reported in units of forward runs.

Optimisers driven by the LSS gradient:
  SGD, SGD+mom, Adam, AdamW   as in the replication scripts (same update rules);
  GN          damped Gauss-Newton, v <- v - lr (J^T J + I)^-1 (J^T r + v), with a
              fresh LSS Jacobian every iteration;
  GN-frozen   the same with the LSS Jacobian of the first run kept throughout
              (the preconditioned SGD of precond_sgd.py with LSS in place of
              finite differences).

Start: one prior draw. Iteration caps: the paper's (100 / 150). Tuning rule: that
of replicate_fig6_sgd.py. The figure ranks every method tested, read from the
caches of the earlier scripts (run those first).

Usage:
    python lss_gradients.py            # verify, run what is not cached, table, figure
    python lss_gradients.py --replot   # table and figure from the caches
    python lss_gradients.py --no-plot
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
from numba import njit
from scipy.linalg import cho_solve_banded, cholesky_banded

import emulator_opt as eo
import lbfgs_test as lb
import lm_wide_step as lw
import precond_sgd as ps
import replicate_fig5_sgd as f5
import replicate_fig6_sgd as f6

PROBLEMS, TARGETS, N_EXP, RELIABLE = lw.PROBLEMS, lw.TARGETS, lw.N_EXP, lw.RELIABLE
ALPHA = 10.0                       # weight of the time dilation, as in Wang et al.
V_BOUND = 50.0
METHODS = ("SGD", "SGD+mom", "Adam", "AdamW", "GN", "GN-frozen")
LABELS = {m: f"{m}, LSS gradient" for m in METHODS[:4]}
LABELS.update({"GN": "Gauss-Newton, LSS Jacobian", "GN-frozen": "Precond. SGD, LSS Jacobian"})
RK4 = f6.ml96.runge_kutta_v        # the authors' integrator (vector forcing)

# Per-problem model set-up. b_par = d(model tendency)/d(whitened unknowns).
SETUP = {
    "const": dict(x0=f5.X0, ic=f5.IC_COV_SQRT, T=f5.T_SIM, wd=f5.WEIGHT_DECAY,
                  forcing=lambda v: np.full(len(f5.X0), f5.to_phi(v)[0]),
                  b_par=np.full((len(f5.X0), 1), float(np.ravel(f5.B_SQRT)[0]))),
    "grid": dict(x0=f6.X0, ic=f6.IC_COV_SQRT, T=f6.T_SIM, wd=f6.ADAMW_DECAY,
                 forcing=f6.to_phi, b_par=np.array(f6.B_SQRT)),
}
LR = {
    "const": {"SGD": (6e-4, 1e-3, 1.3e-3), "SGD+mom": (1e-4, 2e-4), "Adam": (0.1, 0.2, 0.4),
              "AdamW": (0.1, 0.2, 0.4), "GN": (0.5, 0.7, 1.0), "GN-frozen": (0.5, 0.7, 1.0)},
    # Adam at 0.2 and momentum SGD at 2e-4, the best values with random-direction
    # gradients, overshoot into forcings below zero, where LSS fails (see verify()).
    "grid": {"SGD": (1e-3, 1.5e-3), "SGD+mom": (5e-5, 1e-4), "Adam": (0.05, 0.1),
             "AdamW": (0.05, 0.1), "GN": (0.3, 0.5, 1.0), "GN-frozen": (0.3, 0.5)},
}
CONFIGS = {p: [(m, lr) for m in METHODS for lr in LR[p][m]] for p in PROBLEMS}

RESULTS = f5.HERE / "results"
CACHE = RESULTS / "lss_runs.pkl"
CHECK = RESULTS / "lss_check.pkl"
FIGURE = f5.HERE / "lss_gradients.png"


# --------------------------------------------------------------------------
# Least-squares shadowing for Lorenz-96
# --------------------------------------------------------------------------
@njit(cache=True)
def _assemble(Xm, F, dt, alpha):
    """Lower band of the Schur complement S = B B^T + F F^T / alpha^2 of the LSS
    constraints, built from the four non-zeros per row of the Lorenz-96 Jacobian.
    Block i of the constraint matrix B is [E_i, G_i] with E = -I/dt - A/2 and
    G = I/dt - A/2, so S_ii = 2I/dt^2 + A_i A_i^T / 2 + f_i f_i^T / alpha^2 and
    S_(i+1)i = -I/dt^2 + (A_i^T - A_(i+1)) / (2 dt) + A_(i+1) A_i^T / 4."""
    m, n = Xm.shape
    ab = np.zeros((2 * n, m * n))
    A, Ap = np.zeros((n, n)), np.zeros((n, n))
    D, L = np.empty((n, n)), np.empty((n, n))
    for i in range(m):
        x = Xm[i]
        for j in range(n):
            for k in range(n):
                Ap[j, k] = A[j, k]
                A[j, k] = 0.0
        for j in range(n):
            A[j, j] = -1.0
            A[j, (j + 1) % n] = x[j - 1]
            A[j, j - 2] = -x[j - 1]
            A[j, j - 1] = x[(j + 1) % n] - x[j - 2]
        for j in range(n):
            for k in range(n):
                D[j, k] = F[i, j] * F[i, k] / alpha ** 2
                L[j, k] = (Ap[k, j] - A[j, k]) / (2 * dt)
            D[j, j] += 2.0 / dt ** 2
            L[j, j] -= 1.0 / dt ** 2
        for j in range(n):
            for c in (j, (j + 1) % n, (j - 2) % n, (j - 1) % n):      # non-zeros of row j
                a = A[j, c]
                for k in (c, (c - 1) % n, (c + 2) % n, (c + 1) % n):  # rows with a non-zero in c
                    D[j, k] += 0.5 * a * A[k, c]
                    L[j, k] += 0.25 * a * Ap[k, c]
        for c in range(n):
            for r in range(c, n):
                ab[r - c, i * n + c] = D[r, c]
        if i > 0:
            for c in range(n):
                for r in range(n):
                    ab[n + r - c, (i - 1) * n + c] = L[r, c]
    return ab


def _A(x, z):
    """Lorenz-96 Jacobian at x applied to z, along axis 1 (x (m, n) or (m, n, 1))."""
    r = lambda q, k: np.roll(q, k, axis=1)                             # noqa: E731
    return -z + r(x, 1) * (r(z, -1) - r(z, 2)) + (r(x, -1) - r(x, 2)) * r(z, 1)


def _At(x, w):
    """Transpose of the Lorenz-96 Jacobian at x applied to w, along axis 1."""
    r = lambda q, k: np.roll(q, k, axis=1)                             # noqa: E731
    return (-w + r(x, 2) * r(w, 1) - r(x, -1) * r(w, -2) + (r(x, -2) - r(x, 1)) * r(w, -1))


class LSS:
    """Shadowing sensitivities of the time-mean and standard deviation of every
    state component along one trajectory W (m+1, n)."""

    def __init__(self, W, dt, alpha=ALPHA):
        self.m, self.n, self.dt, self.alpha = len(W) - 1, W.shape[1], dt, alpha
        self.Xm = np.ascontiguousarray(0.5 * (W[1:] + W[:-1]))
        self.F = np.ascontiguousarray((W[1:] - W[:-1]) / dt)
        self.chol = cholesky_banded(_assemble(self.Xm, self.F, dt, alpha), lower=True,
                                    overwrite_ab=True, check_finite=False)
        self.mean, self.m2 = self.Xm.mean(0), (self.Xm ** 2).mean(0)
        self.std = np.sqrt(self.m2 - self.mean ** 2)

    def _solve(self, rhs):
        return cho_solve_banded((self.chol, True), rhs, check_finite=False)

    def jacobian(self, b_par):
        """d[mean; std]/d(parameters), shape (2n, p); b_par (n, p) is constant in time."""
        m, n, x = self.m, self.n, self.Xm[:, :, None]
        w = self._solve(np.tile(b_par, (m, 1))).reshape(m, n, -1)
        Atw = _At(x, w)
        v = np.zeros((m + 1, n, w.shape[2]))
        v[:-1] += -w / self.dt - 0.5 * Atw                                # E_i^T w_i
        v[1:] += w / self.dt - 0.5 * Atw                                  # G_i^T w_i
        eta = -np.einsum("ik,ikp->ip", self.F, w) / self.alpha ** 2
        vm = 0.5 * (v[1:] + v[:-1])
        dmean = vm.mean(0) + (eta.T @ (self.Xm - self.mean)).T / m
        dm2 = (np.einsum("ik,ikp->kp", 2 * self.Xm, vm) / m
               + (eta.T @ (self.Xm ** 2 - self.m2)).T / m)
        return np.r_[dmean, (dm2 - 2 * self.mean[:, None] * dmean) / (2 * self.std[:, None])]

    def gradient(self, a, b_par):
        """Gradient with respect to the parameters of a scalar whose derivative with
        respect to [mean; std] is a (2n,): one adjoint back-substitution."""
        m, n = self.m, self.n
        p_m2 = a[n:] / (2 * self.std)
        p_mean = a[:n] - a[n:] * self.mean / self.std
        q = (p_mean[None] + 2 * self.Xm * p_m2[None]) / m
        r = ((self.Xm - self.mean) @ p_mean + (self.Xm ** 2 - self.m2) @ p_m2) / m
        z = np.zeros((m + 1, n))
        z[:-1] += 0.5 * q
        z[1:] += 0.5 * q
        c = ((z[1:] - z[:-1]) / self.dt - 0.5 * _A(self.Xm, z[:-1] + z[1:])
             - self.F * (r / self.alpha ** 2)[:, None])                  # E z_i + G z_(i+1) - ...
        return b_par.T @ self._solve(c.reshape(-1)).reshape(m, n).sum(0)


def run_model(prob, v):
    """One forward run, as the authors' G: returns the trajectory after spin-up and
    the whitened residual of its statistics."""
    P, S = PROBLEMS[prob], SETUP[prob]
    x_init = S["x0"] + S["ic"] @ np.random.normal(0, 1, size=len(S["x0"]))
    W = RK4(S["forcing"](v), x_init, f5.DT, S["T"])[int(f5.SPINUP / f5.DT):]
    return W, P.Rsi @ (np.r_[W.mean(0), W.std(0, ddof=1)] - P.Y)


# --------------------------------------------------------------------------
# Verification and timing (40 unknowns)
# --------------------------------------------------------------------------
def verify():
    """Adjoint/tangent consistency, direction of the LSS gradient against a
    reference built from averaged finite differences, and computing time."""
    out = dict(points=[], timing={})
    np.random.seed(0)
    P, S, n = PROBLEMS["grid"], SETUP["grid"], f6.NX
    v = np.random.normal(0, 1, n)
    W, s = run_model("grid", v)
    lss = LSS(W, f5.DT)
    a = np.random.normal(size=2 * n)
    out["adjoint_vs_tangent"] = float(np.abs(lss.gradient(a, S["b_par"])
                                             - lss.jacobian(S["b_par"]).T @ a).max())
    for prob in PROBLEMS:
        Sp, x = SETUP[prob], np.zeros(PROBLEMS[prob].n)
        W, s = run_model(prob, x)
        t = [time.perf_counter()]
        for _ in range(30):
            run_model(prob, x)
        t.append(time.perf_counter())
        for _ in range(3):
            LSS(W, f5.DT).gradient(np.ones(2 * len(Sp["x0"])), Sp["b_par"])
        t.append(time.perf_counter())
        for _ in range(3):
            LSS(W, f5.DT).jacobian(Sp["b_par"])
        t.append(time.perf_counter())
        run = (t[1] - t[0]) / 30
        out["timing"][prob] = dict(run_ms=1e3 * run, adjoint=(t[2] - t[1]) / 3 / run,
                                   tangent=(t[3] - t[2]) / 3 / run)

    def cos(x, y):
        return float(x @ y / np.linalg.norm(x) / np.linalg.norm(y))

    v_true = np.linalg.solve(f6.B_SQRT, f6.PHI_TRUE - f6.MU)
    v_prior = np.random.normal(0, 1, n)
    # last point: forcing 8 + 10 sin(4 pi l / 40), below zero on part of the grid,
    # where the flow is no longer chaotic
    v_mixed = np.linalg.solve(f6.B_SQRT, 8 + 10 * np.sin(4 * np.pi * np.arange(n) / n) - f6.MU)
    points = (("a prior draw", v_prior), ("halfway to the truth", 0.5 * (v_prior + v_true)),
              ("near the truth", v_true + 0.3 * np.random.normal(0, 1, n)),
              ("forcing < 0 on part of the grid", v_mixed))
    for name, v in points:
        # reference: central differences (step 0.5) of statistics averaged over 60 pairs
        J = np.zeros((len(P.Y), n))
        for j in range(n):
            e = np.zeros(n)
            e[j] = 0.5
            J[:, j] = np.mean([run_model("grid", v + e)[1] - run_model("grid", v - e)[1]
                               for _ in range(60)], 0)
        g_ref = J.T @ np.mean([run_model("grid", v)[1] for _ in range(60)], 0)
        est = {"LSS (1 run)": [], "ordinary adjoint (1 run)": [],
               "random directions, k=20 (40 runs)": [], "wide finite differences (41 runs)": []}
        for _ in range(8):
            W, s = run_model("grid", v)
            est["LSS (1 run)"].append(LSS(W, f5.DT).gradient(P.Rsi.T @ s, S["b_par"]))
            with np.errstate(all="ignore"):
                est["ordinary adjoint (1 run)"].append(f6.misfit_grad_exact(v))
            est["random directions, k=20 (40 runs)"].append(f6.misfit_grad_random(v, 20))
            s0 = run_model("grid", v)[1]
            Jw = np.array([(run_model("grid", v + 12.0 * np.eye(n)[j])[1] - s0) / 12.0
                           for j in range(n)]).T
            est["wide finite differences (41 runs)"].append(Jw.T @ s)
        out["points"].append(dict(
            name=name, ref_norm=float(np.linalg.norm(g_ref)),
            cos={k: [cos(g, g_ref) for g in gs] for k, gs in est.items()},
            norm={k: float(np.median([np.linalg.norm(g) for g in gs]) / np.linalg.norm(g_ref))
                  for k, gs in est.items()}))
    return out


def print_check(chk):
    print(f"LSS adjoint gradient vs tangent Jacobian: max difference "
          f"{chk['adjoint_vs_tangent']:.1e}")
    for prob, t in chk["timing"].items():
        print(f"  {PROBLEMS[prob].label}: forward run {t['run_ms']:.2f} ms; LSS gradient costs "
              f"{t['adjoint']:.0f} forward runs of computing, LSS Jacobian {t['tangent']:.0f}")
    print("Misfit gradient against a reference from averaged finite differences (40 unknowns):")
    for pt in chk["points"]:
        print(f"  at {pt['name']} (|gradient| {pt['ref_norm']:.0f}):")
        for k in pt["cos"]:
            print(f"    {k:36s} cosine {np.mean(pt['cos'][k]):+.2f} "
                  f"(min {np.min(pt['cos'][k]):+.2f}), length ratio {pt['norm'][k]:.3g}")


# --------------------------------------------------------------------------
# Optimisers driven by LSS
# --------------------------------------------------------------------------
def lss_task(task):
    prob, method, lr, seed = task
    P, S = PROBLEMS[prob], SETUP[prob]
    np.random.seed(seed)
    v = np.random.normal(0, 1, size=P.n)
    opt = f5.Optimizer(method, lr, weight_decay=S["wd"]) if method in METHODS[:4] else None
    n_y, eye = len(P.Y), np.eye(P.n)
    hit, pending, rmse, J = {}, list(TARGETS[::-1]), [], None
    runs = n_adj = n_tan = 0
    diverged = False
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(P.max_nfev):
            W, s = run_model(prob, v)
            runs += 1
            rmse.append(float(np.linalg.norm(s) / np.sqrt(n_y)))
            if not np.isfinite(rmse[-1]):
                diverged = True
                break
            while pending and rmse[-1] < pending[0]:
                hit[pending.pop(0)] = (runs, P.to_phi(v))
            if not pending:
                break
            try:
                if opt is not None:
                    g = LSS(W, f5.DT).gradient(P.Rsi.T @ s, S["b_par"])
                    n_adj += 1
                    v = opt.step(v, g)
                else:
                    if J is None or method == "GN":
                        J = P.Rsi @ LSS(W, f5.DT).jacobian(S["b_par"])
                        n_tan += 1
                    v = v - lr * np.linalg.solve(J.T @ J + eye, J.T @ s + v)
            except np.linalg.LinAlgError:
                diverged = True
                break
            if not np.all(np.isfinite(v)) or np.abs(v).max() > V_BOUND:
                diverged = True
                break
    return task, dict(hit=hit, total_runs=runs, n_adj=n_adj, n_tan=n_tan, diverged=diverged,
                      rmse=np.array(rmse),
                      phi_end=np.full(P.n, np.nan) if diverged else P.to_phi(v))


def run_all(res, n_proc):
    jobs = [(p, *cfg, s) for p in PROBLEMS for cfg in CONFIGS[p] for s in range(N_EXP)]
    jobs = [j for j in jobs if j not in res]
    random.Random(0).shuffle(jobs)
    if jobs:
        print(f"Running {len(jobs)} LSS experiments on {n_proc} processes ...", flush=True)
        t0, last = time.time(), time.time()
        with mp.Pool(n_proc) as pool:
            for i, (key, val) in enumerate(pool.imap_unordered(lss_task, jobs, 2), 1):
                res[key] = val
                if i % 500 == 0 or i == len(jobs):
                    print(f"  {i}/{len(jobs)} done ({(time.time() - t0) / 60:.1f} min)",
                          flush=True)
                if time.time() - last > 300:
                    CACHE.write_bytes(pickle.dumps(res))
                    last = time.time()
        CACHE.write_bytes(pickle.dumps(res))
    return res


def summarise(res, chk, prob, cfg, target):
    P, t = PROBLEMS[prob], chk["timing"][prob]
    runs = [res[(prob, *cfg, s)] for s in range(N_EXP)]
    ok = np.array([target in r["hit"] for r in runs])
    cost = np.array([r["hit"][target][0] if target in r["hit"] else r["total_runs"]
                     for r in runs], float)
    # LSS solves made before the target was reached: one per run but the last
    solves = np.maximum(cost - 1, 0)
    if cfg[0] in METHODS[:4]:
        extra = solves * t["adjoint"]
    elif cfg[0] == "GN":
        extra = solves * t["tangent"]
    else:
        extra = np.minimum(solves, 1) * t["tangent"]
    phi = np.array([r["hit"][target][1] if target in r["hit"] else r["phi_end"] for r in runs])
    return dict(cfg=cfg, ok=ok, runs=cost, compute=cost + extra,
                err=np.sqrt(np.mean((phi - P.truth) ** 2, axis=-1)),
                diverged=np.array([r["diverged"] for r in runs]))


def _rank(d):
    ok = d["ok"].mean()
    return (ok < RELIABLE, -min(ok, RELIABLE), d["runs"].mean())


def best(res, chk, prob, method, target):
    return min((summarise(res, chk, prob, cfg, target) for cfg in CONFIGS[prob]
                if cfg[0] == method), key=_rank)


def write_table(res, chk):
    head = ("problem", "method", "target_rmse", "lr", "success_pct", "mean_runs", "p05_runs",
            "p95_runs", "mean_cost_incl_lss_computing", "diverged_pct", "median_rms_err")

    def row(prob, d, t):
        return (prob, d["cfg"][0], t, f"{d['cfg'][1]:g}", f"{100 * d['ok'].mean():.0f}",
                f"{d['runs'].mean():.0f}", f"{np.percentile(d['runs'], 5):.0f}",
                f"{np.percentile(d['runs'], 95):.0f}", f"{d['compute'].mean():.0f}",
                f"{100 * d['diverged'].mean():.0f}", f"{np.nanmedian(d['err']):.2f}")

    rows, full = [head], [head]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for prob in PROBLEMS:
            for m in METHODS:
                rows += [row(prob, best(res, chk, prob, m, t), t) for t in TARGETS]
            for cfg in CONFIGS[prob]:
                full += [row(prob, summarise(res, chk, prob, cfg, t), t) for t in TARGETS]
    for name, table in (("lss_summary.csv", rows), ("lss_all_settings.csv", full)):
        with open(RESULTS / name, "w", newline="") as fh:
            csv.writer(fh).writerows(table)
    width = [max(len(str(r[i])) for r in rows) for i in range(len(head))]
    for r in rows:
        if r[2] in ("target_rmse", 1.0, 1.2):
            print("  ".join(str(c).ljust(w) for c, w in zip(r, width)))
    print(f"(every setting: {RESULTS / 'lss_all_settings.csv'})")


def make_figure(res, chk, target=1.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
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
    rem = pickle.loads(eo.CACHE.read_bytes())
    rlb = pickle.loads(lb.CACHE.read_bytes())
    others = {
        "const": {**f5.summarise_eki(r5), **f5.summarise_grad(r5, f5.H_MAIN)},
        "grid": {**f6.summarise_eki(r6, N_EXP),
                 **f6.summarise_grad(r6, N_EXP, f6.GRAD_METHODS, f6.K_GRID)}}

    fig = plt.figure(figsize=(17.5, 10.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.6, 1, 1], left=0.04, right=0.965, top=0.83,
                          bottom=0.07, wspace=0.97)
    # ---- (a) direction of the gradient estimates ----
    sub = gs[0].subgridspec(2, 1, height_ratios=[1, 0.17], hspace=0.0)
    ax = fig.add_subplot(sub[0])
    kinds = list(chk["points"][0]["cos"])
    marks = {kinds[0]: ("s", INK), kinds[1]: ("X", C["LM"]), kinds[2]: ("D", C["SGD"]),
             kinds[3]: ("o", C["TEKI"])}
    for gi, pt in enumerate(chk["points"]):
        for ki, k in enumerate(kinds):
            y = gi + (ki - 1.5) * 0.17
            cs = np.array(pt["cos"][k])
            ax.plot([cs.min(), cs.max()], [y, y], color=marks[k][1], lw=1.8,
                    solid_capstyle="round", zorder=2)
            ax.scatter(cs.mean(), y, s=64, marker=marks[k][0], color=marks[k][1],
                       edgecolor="white", linewidth=1, zorder=3,
                       label=k if gi == 0 else None)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(range(len(chk["points"])), [pt["name"] for pt in chk["points"]],
                  rotation=90, va="center")
    ax.invert_yaxis()
    ax.set_xlim(-0.78, 1.05)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Cosine with reference gradient\n(marker: mean of 8; bar: range)")
    ax.set_title("(a) Gradient direction, 40 unknowns", fontsize=11, fontweight="bold",
                 loc="left", pad=18)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.12, -0.115), fontsize=8.5, ncol=1,
              handletextpad=0.4, borderaxespad=0)
    # ---- (b), (c) ranking ----
    for col, (tag, prob) in enumerate(zip("bc", PROBLEMS), start=1):
        ax = fig.add_subplot(gs[col])
        P = PROBLEMS[prob]
        rows = [(m, others[prob][(m, target)], C[m], False)
                for m in (*f5.EKI_METHODS, *f5.GRAD_METHODS)]
        rows.append(("LM, wide step", lw.best_forward(rlm, prob, target)[1], C["LM"], False))
        rows += [(ps.LABELS[v], ps.best(rps, prob, v, target), INK, False) for v in ps.VARIANTS]
        for e in eo.EMULATORS:
            d = eo.best(rem, prob, e, target)
            if d is not None:
                rows.append((eo.LABELS[e], d, INK, False))
        for impl, grad in lb.VARIANTS:
            d = lb.best(rlb, prob, impl, grad, target)
            if d is not None:
                rows.append((f"{lb.IMPL[impl]}, "
                             f"{'random dirs.' if grad == 'random' else lb.GRAD[grad]}",
                             d, INK, False))
        rows += [(LABELS[m], best(res, chk, prob, m, target), INK, True) for m in METHODS]
        rows.sort(key=lambda r: (_rank(r[1])[0], r[1]["runs"].mean()))
        ys = np.arange(len(rows))[::-1]
        n_rel = sum(r[1]["ok"].mean() >= RELIABLE for r in rows)
        for y, (label, d, colr, new) in zip(ys, rows):
            rel = d["ok"].mean() >= RELIABLE
            lo, hi = np.percentile(d["runs"], [5, 95])
            if new:
                ax.axhspan(y - 0.5, y + 0.5, color="#f1f1f1", zorder=0, lw=0)
                ax.plot([d["runs"].mean(), d["compute"].mean()], [y, y], color=INK, lw=0.9,
                        ls=(0, (1, 2)), zorder=2)
                ax.scatter(d["compute"].mean(), y, s=46, marker="|", color=INK, linewidth=1.8,
                           zorder=3)
            ax.plot([lo, hi], [y, y], color=colr, lw=1.8, solid_capstyle="round", zorder=2)
            ax.scatter(d["runs"].mean(), y, s=70 if new else 48, zorder=4,
                       marker="s" if new else "o", facecolor=colr if rel else "white",
                       edgecolor="white" if rel else colr, linewidth=1 if rel else 1.6)
            ax.text(1.02, y, f"{100 * d['ok'].mean():.0f}%", transform=ax.get_yaxis_transform(),
                    va="center", ha="left", fontsize=9, color=INK)
        ax.axhline(len(rows) - n_rel - 0.5, color=MUTED, lw=0.8, ls=(0, (4, 3)))
        ax.set_yticks(ys, [lb.SHORT.get(r[0], r[0]) for r in rows], fontsize=9)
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
        ax.set_title(f"({tag}) {P.label}", fontsize=11, fontweight="bold", loc="left", pad=18)
    fig.suptitle("Least-squares shadowing gradients, and every method tested ranked by cost to "
                 f"reach RMSE {target:g}: Gjini et al. (2026) Lorenz-96 problems",
                 fontsize=12.5, fontweight="bold", y=0.985)
    fig.text(0.5, 0.95, f"(b), (c): {N_EXP} experiments each, every method at its tuned setting. "
             "Marker: mean; bar: 5th–95th percentile; experiments that miss the target count "
             "their full cost. Shaded rows use least-squares shadowing (LSS);\ntheir tick mark "
             "adds the computing time of the LSS solves, in forward runs. Filled marker: reaches "
             f"the target in at least {100 * RELIABLE:.0f}% of experiments (above the dashed "
             "line); open: fewer.\nEnsemble and plain SGD-style counts exclude one RMSE-check "
             "run per iteration, as in the paper.",
             ha="center", va="top", fontsize=8.5, color=MUTED, linespacing=1.4)
    fig.savefig(FIGURE, dpi=160, facecolor="white")
    print(f"Figure written to {FIGURE}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--replot", action="store_true")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if CHECK.exists():
        chk = pickle.loads(CHECK.read_bytes())
    else:
        print("Verifying and timing least-squares shadowing ...", flush=True)
        chk = verify()
        CHECK.write_bytes(pickle.dumps(chk))
    print_check(chk)
    res = pickle.loads(CACHE.read_bytes()) if CACHE.exists() else {}
    if not a.replot:
        res = run_all(res, a.procs)
    write_table(res, chk)
    if not a.no_plot:
        make_figure(res, chk)


if __name__ == "__main__":
    main()
