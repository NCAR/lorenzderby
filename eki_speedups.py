#!/usr/bin/env python
"""
Can the ensemble Kalman inversions of Gjini et al. (2026) be made faster on the
40-unknown Lorenz-96 problem (their Figure 6) by using the structure of the
problem?

The ensemble methods of the paper need 70-95 members: an ensemble can only move
within the span of its members, so 40 unknowns need more than 40. Two standard
ways of giving the sample covariances more structure are tested on the paper's
four methods (TEKI, ETKI, IEKF, UKI):

  localized      every sample covariance is multiplied by a Gaspari-Cohn taper
                 of the distance around the ring between the two grid points
                 (covariance localization, as in ensemble weather forecasting);
  pooled         covariances are assumed to depend only on the separation of the
                 two grid points and are averaged over all 40 positions, because
                 the model treats every grid point alike. Each member then gives
                 40 samples of the local response;
  pooled-total   as pooled, but deviations are taken from the mean over members
                 AND grid points instead of the ensemble mean at each grid point,
                 so that differences between grid points count as samples too.

A taper can be combined with pooling. "plain" is the same code with neither,
which must reproduce the paper's method. For ETKI a second kind of localization
is tested as well:

  local          a separate transform for each grid point's forcing, computed
                 from the data and prior terms within the taper's support of
                 that grid point, their error covariance block inverted and
                 weighted by the taper (local analysis, as in the local ensemble
                 transform Kalman filter of Hunt et al. 2007).

All are written in physical variables, which is what makes distance
meaningful (the paper's code works in whitened variables that mix grid points;
the updates do not depend on that choice). With g = [G(phi); phi], z = [y; mu],
Sigma = blockdiag(R, B) and C the (structured) sample covariance of g:

  TEKI  phi_j <- phi_j + C_phi,g (C + Sigma)^-1 (z + eta_j - g_j), eta_j ~ N(0, Sigma).
  ETKI  the paper's transform acts on the ensemble's own deviations, so it cannot
        take a tapered or pooled C. Its gain form can (as in the gain-form ETKF
        of Bishop et al. 2017): with D the deviations of g from the ensemble
        mean and S = Sigma^-1/2 C Sigma^-1/2 + I (symmetric roots),
        mean <- mean + C_phi,g (C + Sigma)^-1 (z - mean of g),
        deviations <- D_phi - C_phi,g Sigma^-1/2 S^-1/2 (S^1/2 + I)^-1 Sigma^-1/2 D.
        With the sample covariance this is the paper's symmetric transform
        exactly (checked to 1e-13). For pooled-total and one member there are
        no deviations: the single run is updated with a gain estimated from
        the differences between its grid points.
  IEKF  (Chada et al. 2021, alpha = 1, as in the paper) H = C_G,phi C_phi,phi^-1,
        K = B H^T (H B H^T + R)^-1, mu_j = mu + sqrt(2) B^1/2 xi_j,
        phi_j <- mu_j + K (y + sqrt(2) R^1/2 eps_j - G(phi_j) - H (mu_j - phi_j)).
        Structure enters through the covariances that define H.
  UKI   mean m and covariance P; sigma points m and m +- sqrt(N) L q_k with
        L L^T = P. The paper uses all N columns (q_k = unit vectors, 2N+1 = 81
        runs per iteration). Here r <= N random orthonormal directions q_k are
        drawn each iteration and the covariances are scaled by N/r, so that
        "ensemble size" is 2r+1; with r = N this is the paper's UKI. C is taken
        about the central run, m <- m + K (z - g_0) with K = C_phi,g (C + Sigma)^-1,
        and P <- C_pp - K C_gp - C_pg K^T + K (C + Sigma) K^T, which equals the
        paper's update when K is the gain of C. For pooled-total only the gain
        uses the deviations from the overall mean.

Start: prior draws (prior mean and covariance for UKI). Stopping rule and
iteration cap: the paper's (RMSE, Eq. 36, of one extra model run at the ensemble
mean; 150 iterations). EVERY model run is counted here, including that extra
run: with ensembles of 2-5 it is no longer negligible. Tuning rule: that of
replicate_fig6_sgd.py.

Not applicable to the one-unknown problem (nothing to localize or pool).

Usage:
    python eki_speedups.py            # run what is not cached, table, figure
    python eki_speedups.py --replot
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

import emulator_opt as eo
import lbfgs_test as lb
import lm_wide_step as lw
import lss_gradients as lss
import precond_sgd as ps
import replicate_fig5_sgd as f5
import replicate_fig6_sgd as f6

N, N_EXP, RELIABLE, TARGETS, MAX_ITER = f6.NX, lw.N_EXP, lw.RELIABLE, f6.TARGETS, f6.MAX_ITER
PHI_BOUND = 150.0                              # |phi - prior mean| beyond this = diverged
METHODS = ("TEKI", "ETKI", "IEKF", "UKI")
VARIANTS = ("plain", "localized", "local", "pooled", "pooled-total")
VLABEL = {"plain": "this script", "localized": "localized", "local": "local analysis",
          "pooled": "symmetry-pooled", "pooled-total": "pooled incl. grid mean"}
# per method and variant: (ensemble sizes, taper half-widths in grid points; None = none).
# For UKI the size is the number of sigma points, 2r + 1. Tapers wider than 10 are
# not positive semi-definite on a ring of 40.
GRIDS = {
    "TEKI": {"plain": ((10, 20, 30, 40, 70, 95), (None,)),
             "localized": ((8, 10, 12, 15, 20, 25, 30, 40), (3, 4, 6, 8)),
             "pooled": ((2, 3, 4, 5, 6, 8, 12), (None, 4, 8)),
             "pooled-total": ((1, 2, 3, 4, 5, 6, 8, 12), (None, 4, 8))},
    "ETKI": {"plain": ((20, 30, 40, 50, 60, 70, 80, 95, 120), (None,)),
             "localized": ((8, 10, 12, 15, 20, 25, 30, 40), (3, 4, 6, 8, 10)),
             "local": ((8, 10, 12, 15, 20, 25, 30, 40), (2, 3, 4, 6, 8, 10)),
             "pooled": ((2, 3, 4, 5, 6, 8, 12), (None, 3, 4, 6, 8, 10)),
             "pooled-total": ((1, 2, 3, 4, 5, 6, 8, 12), (None, 3, 4, 6, 8, 10))},
    "IEKF": {"plain": ((20, 30, 40, 50, 70, 105), (None,)),
             "localized": ((8, 10, 12, 15, 20, 25, 30), (4, 6, 8, 10)),
             "pooled": ((2, 3, 4, 5, 6, 8, 12, 16), (None, 8)),
             "pooled-total": ((1, 2, 3, 4, 5, 6, 8, 12, 16), (None, 8))},
    "UKI": {"plain": ((11, 21, 41, 81), (None,)),
            "localized": ((11, 15, 21, 25, 31, 41), (4, 6, 8, 10)),
            "pooled": ((3, 5, 7, 9, 13), (None, 4, 8, 10)),
            "pooled-total": ((3, 5, 7, 9, 13), (None, 4, 8, 10))}}
CONFIGS = [(m, v, ne, c) for m in METHODS for v in VARIANTS if v in GRIDS[m]
           for ne in GRIDS[m][v][0] for c in GRIDS[m][v][1]]

N_G = 3 * N                                    # [time mean; std; forcing] at each grid point
SIGMA = np.zeros((N_G, N_G))
SIGMA[:2 * N, :2 * N], SIGMA[2 * N:, 2 * N:] = f6.R, f6.B
SIGMA_SQRT = np.zeros((N_G, N_G))
R_SQRT = np.linalg.cholesky(f6.R)
SIGMA_SQRT[:2 * N, :2 * N], SIGMA_SQRT[2 * N:, 2 * N:] = R_SQRT, f6.B_SQRT
Z = np.r_[f6.Y, f6.MU]
_w, _V = np.linalg.eigh(SIGMA)
SIGMA_ISQRT = (_V / np.sqrt(_w)) @ _V.T        # symmetric Sigma^-1/2

RESULTS = f5.HERE / "results"
CACHE = RESULTS / "eki_speedups_runs.pkl"
FIGURE = f5.HERE / "eki_speedups.png"


# --------------------------------------------------------------------------
# Covariance structure
# --------------------------------------------------------------------------
def gaspari_cohn(d, c):
    """Gaspari and Cohn (1999) fifth-order taper: 1 at distance 0, 0 beyond 2c."""
    r, out = np.abs(d) / c, np.zeros(np.shape(d))
    a, b = r <= 1, (r > 1) & (r < 2)
    out[a] = -0.25 * r[a] ** 5 + 0.5 * r[a] ** 4 + 0.625 * r[a] ** 3 - 5 / 3 * r[a] ** 2 + 1
    out[b] = (r[b] ** 5 / 12 - 0.5 * r[b] ** 4 + 0.625 * r[b] ** 3 + 5 / 3 * r[b] ** 2
              - 5 * r[b] + 4 - 2 / (3 * r[b]))
    return out


def taper_matrix(c):
    loc = np.tile(np.arange(N), 3)
    d = np.abs(loc[:, None] - loc[None, :])
    return gaspari_cohn(np.minimum(d, N - d).astype(float), c)


_LAG = (np.arange(N)[None, :] - np.arange(N)[:, None]) % N


def pooled_covariance(A, dof):
    """Covariance of the three fields that depends only on the separation of the
    grid points: the sample covariance of A (3N, members) averaged over all
    rotations of the ring."""
    A3, c = A.reshape(3, N, -1), np.zeros((3, 3, N))
    for k in range(N):
        c[:, :, k] = np.einsum("plj,qlj->pq", A3, np.roll(A3, -k, axis=1)) / dof
    return c[:, :, _LAG].transpose(0, 2, 1, 3).reshape(N_G, N_G)


def structured(D, weight, variant, taper):
    """Covariance sum(D D^T) / weight of deviations D (3N, k), pooled over grid
    points and/or tapered as the variant asks."""
    C = pooled_covariance(D, N * weight) if variant.startswith("pooled") else D @ D.T / weight
    return C if taper is None else C * taper


def about_overall_mean(g):
    """Deviations of each field from its mean over grid points and members."""
    return g - np.repeat(g.reshape(3, N, -1).mean((1, 2)), N)[:, None]


def ensemble_covariance(g, variant, taper):
    ne = g.shape[1]
    if variant == "pooled-total":
        return structured(about_overall_mean(g), ne - 1 / N, variant, taper)
    return structured(g - g.mean(1, keepdims=True), ne - 1, variant, taper)


def model_runs(points):
    """[G(phi); phi] for every column of points."""
    return np.vstack([np.array([f6.ml96.G(points[:, j], *f6.ARGS)
                                for j in range(points.shape[1])]).T, points])


# --------------------------------------------------------------------------
# One iteration of each method. state -> (new state, estimate)
# --------------------------------------------------------------------------
def teki_step(phi, variant, taper):
    g = model_runs(phi)
    C = ensemble_covariance(g, variant, taper)
    eta = SIGMA_SQRT @ np.random.normal(0, 1, size=g.shape)
    phi = phi + C[2 * N:] @ np.linalg.solve(C + SIGMA, Z[:, None] + eta - g)
    return phi, phi.mean(1)


def iekf_step(phi, variant, taper):
    ne = phi.shape[1]
    g = model_runs(phi)
    C = ensemble_covariance(g, variant, taper)
    H = np.linalg.solve(C[2 * N:, 2 * N:], C[2 * N:, :2 * N]).T
    mu_j = f6.MU[:, None] + np.sqrt(2) * f6.B_SQRT @ np.random.normal(0, 1, size=(N, ne))
    A = (f6.Y[:, None] + np.sqrt(2) * R_SQRT @ np.random.normal(0, 1, size=(2 * N, ne))
         - g[:2 * N] - H @ (mu_j - phi))
    phi = mu_j + f6.B @ H.T @ np.linalg.solve(H @ f6.B @ H.T + f6.R, A)
    return phi, phi.mean(1)


def uki_step(state, variant, taper, r):
    m, P = state
    try:
        L = np.linalg.cholesky(P)
    except np.linalg.LinAlgError:              # rank-deficient P (plain, r < N)
        w, V = np.linalg.eigh(P)
        L = V * np.sqrt(np.clip(w, 0, None))
    S = L if r == N else L @ np.linalg.qr(np.random.normal(0, 1, size=(N, r)))[0]
    S = np.sqrt(N) * S
    g = model_runs(np.concatenate([m[:, None], m[:, None] + S, m[:, None] - S], axis=1))
    C = structured(g[:, 1:] - g[:, :1], 2 * r, variant, taper)
    C_gain = C
    if variant == "pooled-total":
        C_gain = structured(about_overall_mean(g), 2 * r + 1 - 1 / N, variant, taper)
    K = np.linalg.solve(C_gain + SIGMA, C_gain[:, 2 * N:]).T
    m = m + K @ (Z - g[:, 0])
    P = C[2 * N:, 2 * N:] - K @ C[:, 2 * N:] - C[2 * N:] @ K.T + K @ (C + SIGMA) @ K.T
    return (m, 0.5 * (P + P.T)), m


def etki_step(phi, variant, taper):
    """ETKI in gain form. With the sample covariance this is the paper's symmetric
    transform exactly; unlike the transform it accepts a tapered or pooled C."""
    g = model_runs(phi)
    gbar = g.mean(1)
    D = g - gbar[:, None]
    C = ensemble_covariance(g, variant, taper)
    m = phi.mean(1) + C[2 * N:] @ np.linalg.solve(C + SIGMA, Z - gbar)
    w, V = np.linalg.eigh(SIGMA_ISQRT @ C @ SIGMA_ISQRT + np.eye(N_G))
    s = np.sqrt(np.clip(w, 1.0, None))
    M = SIGMA_ISQRT @ (V / (s * (s + 1))) @ V.T @ SIGMA_ISQRT
    phi = m[:, None] + D[2 * N:] - C[2 * N:] @ (M @ D)
    return phi, m


def local_domains(c):
    """For each grid point: indices of the entries of g within the taper's support
    and the tapered inverse of their block of Sigma."""
    loc = np.tile(np.arange(N), 3)
    out = []
    for l in range(N):
        d = np.abs(loc - l)
        wgt = gaspari_cohn(np.minimum(d, N - d).astype(float), c)
        idx = np.nonzero(wgt > 0)[0]
        sq = np.sqrt(wgt[idx])
        out.append((idx, sq[:, None] * np.linalg.inv(SIGMA[np.ix_(idx, idx)]) * sq[None, :]))
    return out


def etki_local_step(phi, domains):
    """ETKI with a separate transform for each grid point's forcing, computed from
    the data and prior terms near that grid point (local analysis, as in the local
    ensemble transform Kalman filter of Hunt et al. 2007)."""
    ne = phi.shape[1]
    g = model_runs(phi)
    gbar = g.mean(1)
    D = (g - gbar[:, None]) / np.sqrt(ne - 1)
    new = np.empty_like(phi)
    for l, (idx, s_inv) in enumerate(domains):
        A = D[idx].T @ s_inv
        w, V = np.linalg.eigh(np.eye(ne) + A @ D[idx])
        w = np.clip(w, 1.0, None)
        T = (V / w) @ V.T @ (A @ (Z[idx] - gbar[idx]))[:, None] + np.sqrt(ne - 1) * (
            V / np.sqrt(w)) @ V.T
        new[l] = phi[l].mean() + D[2 * N + l] @ T
    return new, new.mean(1)


# --------------------------------------------------------------------------
# One experiment
# --------------------------------------------------------------------------
def eki_task(task):
    method, variant, ne, c, seed = task
    np.random.seed(seed)
    taper = None if c is None or variant == "local" else taper_matrix(c)
    if method == "UKI":
        state = (f6.MU.copy(), f6.B.copy())
        step = lambda st: uki_step(st, variant, taper, (ne - 1) // 2)     # noqa: E731
    else:
        state = f6.MU[:, None] + f6.B_SQRT @ np.random.normal(0, 1, size=(N, ne))
        if variant == "local":
            domains = local_domains(c)
            step = lambda st: etki_local_step(st, domains)                # noqa: E731
        else:
            fn = {"TEKI": teki_step, "IEKF": iekf_step, "ETKI": etki_step}[method]
            step = lambda st: fn(st, variant, taper)                      # noqa: E731
    rmse, hit, pending, diverged, mean = [], {}, list(TARGETS[::-1]), False, f6.MU
    with np.errstate(all="ignore"):
        for _ in range(MAX_ITER):
            try:
                state, mean = step(state)
            except np.linalg.LinAlgError:
                diverged = True
                break
            if not np.all(np.isfinite(mean)) or np.abs(mean - f6.MU).max() > PHI_BOUND:
                diverged = True
                break
            rmse.append(float(f6._rmse_of(f6.ml96.G(mean, *f6.ARGS))))
            while pending and rmse[-1] < pending[0]:
                hit[pending.pop(0)] = mean.copy()
            if not pending:
                break
    return task, dict(rmse=np.array(rmse), hit=hit, diverged=diverged,
                      phi_end=np.full(N, np.nan) if diverged else mean)


def run_all(res, n_proc):
    jobs = [(*cfg, s) for cfg in CONFIGS for s in range(N_EXP) if (*cfg, s) not in res]
    random.Random(0).shuffle(jobs)
    if jobs:
        print(f"Running {len(jobs)} experiments on {n_proc} processes ...", flush=True)
        t0 = time.time()
        with mp.Pool(n_proc) as pool:
            for i, (key, val) in enumerate(pool.imap_unordered(eki_task, jobs, 4), 1):
                res[key] = val
                if i % 3000 == 0:
                    CACHE.write_bytes(pickle.dumps(res))
                if i % 1000 == 0 or i == len(jobs):
                    print(f"  {i}/{len(jobs)} done ({(time.time() - t0) / 60:.1f} min)",
                          flush=True)
        CACHE.write_bytes(pickle.dumps(res))
    return res


# --------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------
def summarise(res, cfg, target):
    ne, runs = cfg[2], [res[(*cfg, s)] for s in range(N_EXP)]
    ok = np.array([target in r["hit"] for r in runs])
    iters = np.array([np.nonzero(r["rmse"] < target)[0][0] + 1 if o
                      else max(len(r["rmse"]), 1) for r, o in zip(runs, ok)], float)
    phi = np.array([r["hit"][target] if o else r["phi_end"] for r, o in zip(runs, ok)])
    return dict(cfg=cfg, ok=ok, iters=iters, runs=iters * (ne + 1), runs_paper=iters * ne,
                err=np.sqrt(np.mean((phi - f6.PHI_TRUE) ** 2, axis=1)),
                diverged=np.array([r["diverged"] for r in runs]))


def _rank(d):
    ok = d["ok"].mean()
    return (ok < RELIABLE, -min(ok, RELIABLE), d["runs"].mean())


def best(res, method, variant, target, ne=None):
    return min((summarise(res, cfg, target) for cfg in CONFIGS
                if cfg[:2] == (method, variant) and ne in (None, cfg[2])), key=_rank)


def write_table(res):
    head = ("method", "variant", "target_rmse", "n_e", "taper", "success_pct",
            "mean_iterations", "mean_runs_all", "p05_runs", "p95_runs", "mean_runs_excl_check",
            "diverged_pct", "median_rms_err")

    def row(d, t):
        m, v, ne, c = d["cfg"]
        return (m, v, t, ne, "none" if c is None else c, f"{100 * d['ok'].mean():.0f}",
                f"{d['iters'].mean():.1f}", f"{d['runs'].mean():.0f}",
                f"{np.percentile(d['runs'], 5):.0f}", f"{np.percentile(d['runs'], 95):.0f}",
                f"{d['runs_paper'].mean():.0f}", f"{100 * d['diverged'].mean():.0f}",
                f"{np.nanmedian(d['err']):.2f}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rows = [head] + [row(best(res, m, v, t), t) for m in METHODS for v in VARIANTS
                         if v in GRIDS[m] for t in TARGETS]
        full = [head] + [row(summarise(res, cfg, t), t) for cfg in CONFIGS for t in TARGETS]
    for name, table in (("eki_speedups_summary.csv", rows),
                        ("eki_speedups_all_settings.csv", full)):
        with open(RESULTS / name, "w", newline="") as fh:
            csv.writer(fh).writerows(table)
    width = [max(len(str(r[i])) for r in rows) for i in range(len(head))]
    for r in rows:
        if r[2] in ("target_rmse", 1.0):
            print("  ".join(str(c).ljust(w) for c, w in zip(r, width)))
    print(f"(all targets: {RESULTS / 'eki_speedups_summary.csv'}; every setting: "
          f"{RESULTS / 'eki_speedups_all_settings.csv'})")


def paper_scan(method, target):
    """The authors' code at every ensemble size they scan, from the Fig. 6 cache,
    with the check run added: (n_e, success rate, mean runs)."""
    cached = pickle.loads((RESULTS / "fig6_raw_runs.pkl").read_bytes())["eki"]
    runs = [cached[(method, s)] for s in range(N_EXP)]
    out = []
    for j, ne in enumerate(f6.NE_VALS[method]):
        hits = [f6._iters_to(r[j]["rmse"], target) for r in runs]
        iters = np.array([h[0] for h in hits], float)
        out.append((int(ne), np.mean([h[1] for h in hits]), (iters * (ne + 1)).mean()))
    return out


# --------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------
def make_figure(res, target=1.0):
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
    fig = plt.figure(figsize=(17.5, 15.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 0.92], left=0.055, right=0.955, top=0.872,
                          bottom=0.048, wspace=0.62)
    left = gs[0].subgridspec(len(METHODS), 1, hspace=0.14)

    # ---- (a)-(d) cost against ensemble size, one panel per method ----
    marks = {"localized": ("s", "-"), "local": ("P", (0, (1, 1.5))), "pooled": ("D", "-"),
             "pooled-total": ("^", (0, (4, 2)))}
    for i, (tag, method) in enumerate(zip("abcd", METHODS)):
        ax = fig.add_subplot(left[i])
        colr = C[method]

        def curve(pts, marker, ls):
            ne, ok, runs = (np.array(x, float) for x in zip(*pts))
            rel = ok >= RELIABLE
            ax.plot(ne, runs, color=colr, lw=1.8, ls=ls, zorder=2)
            ax.scatter(ne[rel], runs[rel], s=52, marker=marker, color=colr, edgecolor="white",
                       linewidth=1, zorder=4)
            ax.scatter(ne[~rel], runs[~rel], s=44, marker=marker, facecolor="white",
                       edgecolor=colr, linewidth=1.6, zorder=3)

        def pts(variant):
            ds = [best(res, method, variant, target, ne) for ne in GRIDS[method][variant][0]]
            return [(d["cfg"][2], d["ok"].mean(), d["runs"].mean()) for d in ds]

        curve(paper_scan(method, target), "o", "-")
        plain = pts("plain")
        ax.scatter([q[0] for q in plain], [q[2] for q in plain], s=62, marker="x", color=INK,
                   linewidth=1.5, zorder=5)
        for v, (marker, ls) in marks.items():
            if v in GRIDS[method]:
                curve(pts(v), marker, ls)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.85, 240)
        ax.set_ylim(5, 9000)
        ax.set_xticks([1, 2, 3, 5, 8, 12, 20, 30, 40, 70, 95, 195],
                      ["1", "2", "3", "5", "8", "12", "20", "30", "40", "70", "95", "195"])
        ax.minorticks_off()
        ax.axvline(N, color=MUTED, lw=0.8, ls=(0, (2, 3)))
        ax.set_ylabel("Mean forward runs")
        ax.text(0.012, 0.95, f"({tag}) {method}", transform=ax.transAxes, ha="left", va="top",
                fontsize=11, fontweight="bold")
        if i == 0:
            ax.text(N * 0.96, 0.97, "40 unknowns", rotation=90, ha="right", va="top",
                    fontsize=8.5, color=MUTED, transform=ax.get_xaxis_transform())
            from matplotlib.lines import Line2D
            key = [Line2D([], [], color=INK, marker="o", lw=1.8, ms=6, label="authors' code"),
                   Line2D([], [], color=INK, marker="x", lw=0, ms=7, mew=1.5,
                          label="this script, no taper or pooling"),
                   Line2D([], [], color=INK, marker="s", lw=1.8, ms=6, label="localized"),
                   Line2D([], [], color=INK, marker="D", lw=1.8, ms=6, label="symmetry-pooled"),
                   Line2D([], [], color=INK, marker="^", lw=1.8, ms=6, ls=(0, (4, 2)),
                          label="pooled incl. grid mean"),
                   Line2D([], [], color=INK, marker="P", lw=1.8, ms=7, ls=(0, (1, 1.5)),
                          label="local analysis (ETKI only)")]
            ax.legend(handles=key, loc="lower left", bbox_to_anchor=(0, 1.02), ncol=3,
                      fontsize=9, handlelength=2.6, columnspacing=1.6, borderaxespad=0)
        if i < len(METHODS) - 1:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("Ensemble size (model runs per iteration, before the check run)")

    # ---- (e) ranking of every method ----
    ax = fig.add_subplot(gs[1])
    r6 = pickle.loads((RESULTS / "fig6_raw_runs.pkl").read_bytes())
    rlm = pickle.loads((RESULTS / "lm_wide_step_runs.pkl").read_bytes())
    rps = pickle.loads(ps.CACHE.read_bytes())
    rem = pickle.loads(eo.CACHE.read_bytes())
    rlb = pickle.loads(lb.CACHE.read_bytes())
    rls, chk = pickle.loads(lss.CACHE.read_bytes()), pickle.loads(lss.CHECK.read_bytes())
    eki = f6.summarise_eki(r6, N_EXP)
    grad = f6.summarise_grad(r6, N_EXP, f6.GRAD_METHODS, f6.K_GRID)
    rows = []
    for m in f5.EKI_METHODS:                       # add the check run to the authors' counts
        d = eki[(m, target)]
        rows.append((m, dict(ok=d["ok"], runs=d["iters"] * (d["ne"] + 1)), C[m], False))
    rows += [(m, grad[(m, target)], C[m], False) for m in f5.GRAD_METHODS]
    rows.append(("LM, wide step", lw.best_forward(rlm, "grid", target)[1], C["LM"], False))
    rows += [(ps.LABELS[v], ps.best(rps, "grid", v, target), INK, False) for v in ps.VARIANTS]
    for e in eo.EMULATORS:
        d = eo.best(rem, "grid", e, target)
        if d is not None:
            rows.append((eo.LABELS[e], d, INK, False))
    for impl, grad_kind in lb.VARIANTS:
        d = lb.best(rlb, "grid", impl, grad_kind, target)
        if d is not None:
            rows.append((f"{lb.IMPL[impl]}, "
                         f"{'random dirs.' if grad_kind == 'random' else lb.GRAD[grad_kind]}",
                         d, INK, False))
    rows += [(lss.LABELS[m], lss.best(rls, chk, "grid", m, target), INK, False)
             for m in lss.METHODS]
    rows += [(f"{m}, {VLABEL[v]}", best(res, m, v, target), C[m], True)
             for m in METHODS for v in VARIANTS[1:] if v in GRIDS[m]]
    rows.sort(key=lambda r: (_rank(r[1])[0], r[1]["runs"].mean()))
    ys = np.arange(len(rows))[::-1]
    n_rel = sum(r[1]["ok"].mean() >= RELIABLE for r in rows)
    for y, (label, d, colr, new) in zip(ys, rows):
        rel = d["ok"].mean() >= RELIABLE
        lo, hi = np.percentile(d["runs"], [5, 95])
        if new:
            ax.axhspan(y - 0.5, y + 0.5, color="#f1f1f1", zorder=0, lw=0)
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
    ax.set_title("(e) Every method tested, 40 unknowns", fontsize=11, fontweight="bold",
                 loc="left", pad=18)

    fig.suptitle("Ensemble Kalman inversion with localized and symmetry-pooled covariances: "
                 "Gjini et al. (2026) Lorenz-96 problem with 40 unknown forcings",
                 fontsize=12.5, fontweight="bold", y=0.988)
    fig.text(0.5, 0.968, f"{N_EXP} experiments per setting; forward runs to reach RMSE "
             f"{target:g}; experiments that miss it count their full cost. Filled marker: "
             f"reached in at least {100 * RELIABLE:.0f}% of experiments; open: fewer.\n"
             "Every run is counted, including the RMSE-check run at the ensemble mean after "
             "each iteration (also added to the authors' ensemble rows here; the plain "
             "SGD-style rows exclude it, as in the paper).\n(a)–(d) Best taper width at each "
             "ensemble size; for UKI the size is the number of sigma points.\n(e) Marker: mean; "
             "bar: 5th–95th "
             "percentile; every method at its tuned setting; shaded rows are the new ensemble "
             "variants; methods above the dashed line reach the target in at least "
             f"{100 * RELIABLE:.0f}% of experiments.",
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
    res = pickle.loads(CACHE.read_bytes()) if CACHE.exists() else {}
    res = {(k if len(k) == 5 else ("TEKI", *k)): v for k, v in res.items()}  # older cache
    if not a.replot:
        res = run_all(res, a.procs)
    write_table(res)
    if not a.no_plot:
        make_figure(res)


if __name__ == "__main__":
    main()
