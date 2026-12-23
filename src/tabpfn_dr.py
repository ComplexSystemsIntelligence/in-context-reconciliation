"""
tabpfn_dr.py -- Data reconciliation with the local conditionals of a tabular
foundation model (TabPFN).

Reference implementation and experiment driver.

The module is self-contained. It
  * generates the synthetic benchmarks (linear-Gaussian networks,
    flowsheet-type linear networks, a bilinear mixer-splitter flowsheet),
  * extracts local conditional distributions from TabPFN by quantile matching
    and reconstructs the local precision matrix,
  * extracts the same local summaries from linear-Gaussian conditionals,
    globally and on the k nearest historical rows (backend ablation),
  * runs the hybrid, Tweedie, robust and model-free estimators
    and the baselines, computes the validation diagnostics and
    the metrics,
  * writes the result tables, figures and values (results/*.tex, figures/*.pdf).

Every run is stored as a JSON file, so an interrupted Colab session can be
resumed without recomputation.

Backends for the conditional model
  "tabpfn"   : TabPFNRegressor (the default network)
  "lingauss" : global linear-Gaussian conditionals; used for smoke tests of
               the pipeline without a GPU or model download.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
import warnings
from dataclasses import asdict, dataclass

import numpy as np
from scipy import linalg, optimize, stats

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class Config:
    mode: str = "full"            # "full" or "quick"
    backend: str = "tabpfn"       # "tabpfn", "sdm" (Kumo Tabular, TabICLv2) or "lingauss"
    tabpfn_version: str = "v2"    # v2 weights are not gated; v2.5+ need license acceptance
    n_estimators: int = 4
    device: str = "auto"
    R: int = 20                   # replicates per configuration
    n_hist: int = 500             # context (historical) rows
    n_test: int = 100             # test observations per replicate
    fd_step: float = 1.0          # finite-difference step, in units of the global conditional scale
    alpha: float = 0.05           # family-wise level of the gross-error tests
    eta: float = 0.10             # contamination prior (robust estimators)
    b: float = 10.0               # contamination scale factor (robust estimators)
    chunk: int = 2048             # rows per TabPFN predict call
    seed: int = 2026
    out_dir: str = "results"
    fig_dir: str = "figures"
    run_dir: str = "runs"

    @staticmethod
    def quick(**kw) -> "Config":
        c = Config(mode="quick", R=2, n_hist=300, n_test=40)
        for k, v in kw.items():
            setattr(c, k, v)
        return c


# ---------------------------------------------------------------------------
# Synthetic process systems
# ---------------------------------------------------------------------------


class LinearNetwork:
    """Random flow network: units (nodes) and measured streams.

    Balances: A x = 0, A = unit-stream incidence matrix (+1 in, -1 out).
    """

    def __init__(self, n_streams: int, rng: np.random.Generator):
        # Identifiability of diagonal noise variances from constraint residuals
        # (Almasy & Mah, 1984) requires distinct outer products a_i a_i' of the
        # incidence columns: hence no parallel streams and at most one
        # environment stream (feed or product) per unit.
        U = max(2, n_streams // 2)
        streams = [(-1, 0), (0, 1)]           # (src, dst); -1 = environment
        for u in range(2, U):
            streams.append((int(rng.integers(0, u)), u))
        env = {0}
        children = {s for s, _ in streams if s >= 0}
        for u in range(U):
            if u not in children:
                streams.append((u, -1))
                env.add(u)
        pairs = {(s, t) for s, t in streams if s >= 0 and t >= 0}
        tries = 0
        while len(streams) < n_streams and tries < 10000:
            tries += 1
            if rng.random() < 0.7:
                a_, b_ = sorted(int(v) for v in rng.choice(U, size=2, replace=False))
                if (a_, b_) not in pairs:
                    pairs.add((a_, b_))
                    streams.append((a_, b_))
            else:
                free = [u for u in range(U) if u not in env]
                if free:
                    u = int(rng.choice(free))
                    streams.append((-1, u))
                    env.add(u)
        self.streams = streams
        self.U, self.d = U, len(self.streams)
        A = np.zeros((U, self.d))
        for j, (s, t) in enumerate(self.streams):
            if t >= 0:
                A[t, j] += 1.0
            if s >= 0:
                A[s, j] -= 1.0
        self.A = A
        self.c = np.zeros(U)
        self.feed_idx = [j for j, (s, _) in enumerate(self.streams) if s < 0]
        self.feed_base = rng.uniform(50, 150, size=len(self.feed_idx))
        self.out_of = {u: [j for j, (s, _) in enumerate(self.streams) if s == u] for u in range(U)}
        self.split_base = {u: rng.dirichlet(5 * np.ones(len(v))) for u, v in self.out_of.items()}
        self.names = [f"F{j + 1}" for j in range(self.d)]
        self.nonlinear = False

    def sample_states(self, n: int, rng: np.random.Generator, kind: str = "flowsheet") -> np.ndarray:
        if kind == "gauss_state":
            x0 = self.sample_states(1, np.random.default_rng(0), "base")[0]
            N = linalg.null_space(self.A)
            tau = 0.10 * x0.mean()
            theta = rng.normal(0.0, tau, size=(n, N.shape[1]))
            return x0[None, :] + theta @ N.T
        X = np.zeros((n, self.d))
        for t in range(n):
            base = kind == "base"
            f = self.feed_base * (1.0 if base else rng.lognormal(0.0, 0.25, len(self.feed_base)))
            x = np.zeros(self.d)
            x[self.feed_idx] = f
            for u in range(self.U):
                inflow = sum(x[j] for j, (_, dst) in enumerate(self.streams) if dst == u)
                w = self.split_base[u] * (1.0 if base else rng.lognormal(0.0, 0.15, len(self.split_base[u])))
                w = w / w.sum()
                for k, j in enumerate(self.out_of[u]):
                    x[j] = inflow * w[k]
            X[t] = x
        return X

    def g(self, x):
        return self.A @ x - self.c

    def J(self, x):
        return self.A


class MixerSplitter:
    """Nonlinear flowsheet: two mixers in series and a splitter.

    Variables: F1..F7, c1..c7 (flows and a component concentration).
    Balances (7): 3 total-mass, 2 bilinear component, 2 splitter-composition.
    """

    def __init__(self):
        self.d = 14
        self.names = [f"F{j}" for j in range(1, 8)] + [f"c{j}" for j in range(1, 8)]
        self.nonlinear = True
        self.k = 7

    def sample_states(self, n, rng, kind="flowsheet"):
        F1 = 100 * rng.lognormal(0, 0.25, n)
        F2 = 60 * rng.lognormal(0, 0.25, n)
        F4 = 80 * rng.lognormal(0, 0.25, n)
        s = np.clip(0.4 * rng.lognormal(0, 0.15, n), 0.1, 0.9)
        c1 = 0.2 * rng.lognormal(0, 0.2, n)
        c2 = 0.6 * rng.lognormal(0, 0.2, n)
        c4 = 0.4 * rng.lognormal(0, 0.2, n)
        F3 = F1 + F2
        c3 = (F1 * c1 + F2 * c2) / F3
        F5 = F3 + F4
        c5 = (F3 * c3 + F4 * c4) / F5
        F6 = s * F5
        F7 = F5 - F6
        return np.column_stack([F1, F2, F3, F4, F5, F6, F7, c1, c2, c3, c4, c5, c5, c5])

    def g(self, x):
        F, c = x[:7], x[7:]
        return np.array([
            F[0] + F[1] - F[2],
            F[2] + F[3] - F[4],
            F[4] - F[5] - F[6],
            F[0] * c[0] + F[1] * c[1] - F[2] * c[2],
            F[2] * c[2] + F[3] * c[3] - F[4] * c[4],
            c[5] - c[4],
            c[6] - c[4],
        ])

    def J(self, x):
        F, c = x[:7], x[7:]
        J = np.zeros((7, 14))
        J[0, [0, 1, 2]] = [1, 1, -1]
        J[1, [2, 3, 4]] = [1, 1, -1]
        J[2, [4, 5, 6]] = [1, -1, -1]
        J[3, [0, 1, 2]] = [c[0], c[1], -c[2]]
        J[3, [7, 8, 9]] = [F[0], F[1], -F[2]]
        J[4, [2, 3, 4]] = [c[2], c[3], -c[4]]
        J[4, [9, 10, 11]] = [F[2], F[3], -F[4]]
        J[5, [11, 12]] = [-1, 1]
        J[6, [11, 13]] = [-1, 1]
        return J


class HeatExchangerNetwork:
    """Heat-exchanger network of Swartz (1989), as given by Romagnoli & Sanchez
    (1999, Example 5.4) and in the benchmark collection of do Valle et al. (2018):
    four counter-current exchangers, a splitter and a mixer; 15 flows and 15
    temperatures; 17 balances (10 mass balances, 5 energy balances with
    quadratic enthalpies, 2 temperature equalities at the splitter).  Six flows
    and ten temperatures are measured; the 14 other variables are unmeasured.
    Measurement standard deviations: 2% of the nominal flow, 0.75 K.

    The benchmark defines a single steady state.  Operating histories are
    generated around it by varying the four inlet flows and temperatures, the
    split fraction and the four heat-transfer coefficients, and solving the
    network with a counter-current exchanger model (log-mean temperature
    difference) whose UA values reproduce the nominal state.  Reconciliation
    uses only the 17 balances of the benchmark; no method is given the
    exchanger model.

    In measured space the balances reduce to k = 3 equations (projection on the
    left null space of the Jacobian of the unmeasured variables, Crowe et al.
    1983); 10 measured variables are redundant and 6 are not.
    """
    streams = ["A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "B1", "B2", "B3", "C1", "C2", "D1", "D2"]
    F_nom = np.array([954.4, 954.4, 401.7, 401.7, 401.7, 552.7, 552.7, 954.4,
                      253.2, 253.2, 253.2, 308.1, 308.1, 680.1, 680.1])
    T_nom = np.array([473.8, 491.78, 491.78, 530.09, 616.31, 491.78, 619.0, 617.87,
                      627.71, 570.00, 504.84, 699.99, 600.74, 662.82, 558.34])
    nu = np.array([[-6.8909] * 8 + [-14.8538] * 3 + [-28.2807] * 2 + [-11.4172] * 2,
                   [0.0991] * 8 + [0.1333] * 3 + [0.1385] * 2 + [0.1229] * 2,
                   [1.1081e-4] * 8 + [7.539e-5] * 3 + [9.043e-5] * 2 + [7.94e-5] * 2])
    MASS = [[(0, 1), (1, -1)], [(9, 1), (10, -1)], [(1, 1), (2, -1), (5, -1)], [(2, 1), (3, -1)],
            [(8, 1), (9, -1)], [(3, 1), (4, -1)], [(11, 1), (12, -1)], [(4, 1), (6, 1), (7, -1)],
            [(5, 1), (6, -1)], [(13, 1), (14, -1)]]
    ENERGY = [[(0, 1), (1, -1), (9, 1), (10, -1)], [(2, 1), (3, -1), (8, 1), (9, -1)],
              [(3, 1), (4, -1), (11, 1), (12, -1)], [(4, 1), (6, 1), (7, -1)],
              [(5, 1), (6, -1), (13, 1), (14, -1)]]
    TEMP = [[(1, 1), (2, -1)], [(1, 1), (5, -1)]]
    # (cold in, cold out, hot in, hot out) per exchanger
    EXCH = [(0, 1, 9, 10), (2, 3, 8, 9), (3, 4, 11, 12), (5, 6, 13, 14)]
    meas_F = [0, 2, 5, 8, 11, 14]                 # A1, A3, A6, B1, C1, D2
    meas_T = [0, 2, 3, 4, 6, 7, 8, 11, 13, 14]    # A1, A3, A4, A5, A7, A8, B1, C1, D1, D2

    KNOWN_ROWS = {"all": list(range(17)),                       # 10 mass, 5 energy, 2 temperature
                  "mass": list(range(10)) + [15, 16]}           # energy balances unknown

    def __init__(self, hrange=1.0, known="all"):
        """hrange multiplies the spread of the operating states (E9); known selects
        the balances given to the reconciliation methods ("all" or "mass": mass
        balances and splitter temperature equalities only).  The process itself
        always obeys all 17 balances."""
        self.nonlinear = True
        self.hrange = float(hrange)
        self.known = known
        self.rows = np.array(self.KNOWN_ROWS[known])
        self.meas = np.array(self.meas_F + [15 + j for j in self.meas_T])
        self.unmeas = np.array([j for j in range(30) if j not in set(self.meas.tolist())])
        self.d = len(self.meas)
        self.names = ([f"F_{self.streams[j]}" for j in self.meas_F]
                      + [f"T_{self.streams[j]}" for j in self.meas_T])

        def sign_matrix(rows):
            M = np.zeros((len(rows), 15))
            for r, terms in enumerate(rows):
                for j, s in terms:
                    M[r, j] = s
            return M
        self.Mm, self.Me, self.Mt = sign_matrix(self.MASS), sign_matrix(self.ENERGY), sign_matrix(self.TEMP)
        # row scaling (mass ~1e2, energy ~1e4, temperature ~1); it does not change the constraint set
        self.rs_all = np.array([1e-2] * 10 + [1e-4] * 5 + [1.0] * 2)
        z0 = np.concatenate([self.F_nom, self.T_nom])
        # number of reduced balances of the complete physics (used by the model-free methods)
        Jall = self._jac_all(z0)
        self.k_mf = linalg.null_space(Jall[:, self.unmeas].T).shape[1]
        Jz = self.jac_full(z0)
        self.Q0 = linalg.null_space(Jz[:, self.unmeas].T).T    # fixed reduction of the balances
        self.k = self.Q0.shape[0]
        self.sigma = np.concatenate([0.02 * self.F_nom[self.meas_F], np.full(len(self.meas_T), 0.75)])
        self.UA_nom = np.array([q / lm for q, lm in (self._duty_lmtd(z0, j) for j in range(4))])
        self.alpha_nom = self.F_nom[2] / self.F_nom[0]
        A = self.J(z0[self.meas])
        self.redundant_known = np.abs(A).max(axis=0) > 1e-8 * np.abs(A).max()
        if known == "all":
            self.redundant = self.redundant_known
        else:   # evaluation always uses the redundancy of the complete physics
            self.full = HeatExchangerNetwork(hrange, "all")
            self.redundant = self.full.redundant

    # ------------------------------------------------------------ balances
    def h(self, T):
        return self.nu[0] + self.nu[1] * T + self.nu[2] * T ** 2

    def _g_all(self, z):
        F, T = z[:15], z[15:]
        return self.rs_all * np.concatenate([self.Mm @ F, self.Me @ (F * self.h(T)), self.Mt @ T])

    def _jac_all(self, z):
        F, T = z[:15], z[15:]
        h, dh = self.h(T), self.nu[1] + 2 * self.nu[2] * T
        top = np.hstack([self.Mm, np.zeros((10, 15))])
        mid = np.hstack([self.Me * h[None, :], self.Me * (F * dh)[None, :]])
        bot = np.hstack([np.zeros((2, 15)), self.Mt])
        return self.rs_all[:, None] * np.vstack([top, mid, bot])

    def g_full(self, z):
        """Known balances (all 17 unless self.known restricts them)."""
        return self._g_all(z)[self.rows]

    def jac_full(self, z):
        return self._jac_all(z)[self.rows]

    def _compose(self, x, u):
        z = np.empty(30)
        z[self.meas] = x
        z[self.unmeas] = u
        return z

    def u_star(self, x, iters=30):
        """Least-squares values of the unmeasured variables for given measured ones."""
        u = np.concatenate([self.F_nom, self.T_nom])[self.unmeas].copy()
        for _ in range(iters):
            z = self._compose(x, u)
            du = -np.linalg.lstsq(self.jac_full(z)[:, self.unmeas], self.g_full(z), rcond=None)[0]
            u = u + du
            if np.linalg.norm(du) <= 1e-12 * (1 + np.linalg.norm(u)):
                break
        return u

    def g(self, x):
        """Reduced balance residuals in measured space (fixed reduction Q0)."""
        return self.Q0 @ self.g_full(self._compose(x, self.u_star(x)))

    def J(self, x):
        """Jacobian of the reduced residuals, Q0 (I - Ju Ju^+) Jx at (x, u*(x))."""
        Jz = self.jac_full(self._compose(x, self.u_star(x)))
        Jx, Ju = Jz[:, self.meas], Jz[:, self.unmeas]
        return self.Q0 @ (Jx - Ju @ np.linalg.lstsq(Ju, Jx, rcond=None)[0])

    def reconcile(self, y, S, iters=50, tol=1e-10):
        """Weighted least squares with unmeasured variables: Gauss-Newton steps on
        the balances projected onto the left null space of Ju (Crowe et al., 1983)."""
        x, u = y.copy(), self.u_star(y)
        for _ in range(iters):
            z = self._compose(x, u)
            g, Jz = self.g_full(z), self.jac_full(z)
            Jx, Ju = Jz[:, self.meas], Jz[:, self.unmeas]
            Q = linalg.null_space(Ju.T).T
            A, c = Q @ Jx, Q @ (Jx @ x - g)
            SA = S @ A.T
            xn = y - SA @ np.linalg.solve(A @ SA, A @ y - c)
            u = u - np.linalg.lstsq(Ju, g + Jx @ (xn - x), rcond=None)[0]
            done = np.linalg.norm(xn - x) <= tol * (1 + np.linalg.norm(x))
            x = xn
            if done:
                break
        return x

    # ------------------------------------------------------------ simulation
    @staticmethod
    def _lmtd(d1, d2):
        d1, d2 = max(d1, 1e-6), max(d2, 1e-6)
        return d1 if abs(d1 - d2) < 1e-9 else (d1 - d2) / math.log(d1 / d2)

    def _duty_lmtd(self, z, j):
        F, T = z[:15], z[15:]
        h = self.h(T)
        ci, co, hi, ho = self.EXCH[j]
        q = 0.5 * (F[ci] * (h[co] - h[ci]) + F[hi] * (h[hi] - h[ho]))
        return q, self._lmtd(T[hi] - T[co], T[ho] - T[ci])

    def simulate(self, FA, TA1, FB, TB1, FC, TC1, FD, TD1, alpha, UA):
        """Steady state of the network for given inlets, split fraction and UA values."""
        nu = self.nu

        def hs(j, T):
            return nu[0, j] + nu[1, j] * T + nu[2, j] * T ** 2
        F3 = alpha * FA
        F6 = FA - F3

        def ex(Fc, jc, Tci, Tco, Fh, jh, Thi, Tho, ua):
            q = Fc * (hs(jc, Tco) - hs(jc, Tci))
            return [q - Fh * (hs(jh, Thi) - hs(jh, Tho)), q - ua * self._lmtd(Thi - Tco, Tho - Tci)]

        def f12(v):          # exchangers 1 and 2 are coupled through streams A and B
            TA2, TB3, TA4, TB2 = v
            return ex(FA, 0, TA1, TA2, FB, 8, TB2, TB3, UA[0]) + ex(F3, 0, TA2, TA4, FB, 8, TB1, TB2, UA[1])
        TA2, TB3, TA4, TB2 = optimize.fsolve(f12, self.T_nom[[1, 10, 3, 9]], xtol=1e-12)
        TA5, TC2 = optimize.fsolve(lambda v: ex(F3, 0, TA4, v[0], FC, 11, TC1, v[1], UA[2]),
                                   self.T_nom[[4, 12]], xtol=1e-12)
        TA7, TD2 = optimize.fsolve(lambda v: ex(F6, 0, TA2, v[0], FD, 13, TD1, v[1], UA[3]),
                                   self.T_nom[[6, 14]], xtol=1e-12)
        Hm = (F3 * hs(0, TA5) + F6 * hs(0, TA7)) / FA
        a, b, c = nu[2, 0], nu[1, 0], nu[0, 0] - Hm
        TA8 = (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)
        F = np.array([FA, FA, F3, F3, F3, F6, F6, FA, FB, FB, FB, FC, FC, FD, FD])
        T = np.array([TA1, TA2, TA2, TA4, TA5, TA2, TA7, TA8, TB1, TB2, TB3, TC1, TC2, TD1, TD2])
        return np.concatenate([F, T])

    def sample_full(self, n, rng, sd_flow=0.08, sd_temp=4.0, sd_split=0.05, sd_ua=0.05):
        """Operating states: inlet flows log-normal (8%), inlet temperatures normal
        (4 K), split fraction log-normal (5%), UA values log-normal (5%)."""
        out = np.empty((n, 30))
        t = 0
        while t < n:
            lf = np.exp(rng.normal(0.0, sd_flow, 4))
            dT = rng.normal(0.0, sd_temp, 4)
            alpha = float(np.clip(self.alpha_nom * math.exp(rng.normal(0.0, sd_split)), 0.2, 0.8))
            UA = self.UA_nom * np.exp(rng.normal(0.0, sd_ua, 4))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    z = self.simulate(self.F_nom[0] * lf[0], self.T_nom[0] + dT[0],
                                      self.F_nom[8] * lf[1], self.T_nom[8] + dT[1],
                                      self.F_nom[11] * lf[2], self.T_nom[11] + dT[2],
                                      self.F_nom[13] * lf[3], self.T_nom[13] + dT[3], alpha, UA)
                except (ValueError, FloatingPointError):
                    continue
            # keep only converged states with positive approach temperatures; the
            # nominal-range sampler (hrange = 1) never rejects (checked), so E8 is unchanged
            if not (np.all(np.isfinite(z)) and np.abs(self._g_all(z)).max() < 1e-8
                    and all(self._approach_ok(z, j) for j in range(4))):
                continue
            out[t] = z
            t += 1
        return out

    def _approach_ok(self, z, j):
        T = z[15:]
        ci, co, hi, ho = self.EXCH[j]
        return T[hi] - T[co] > 0.5 and T[ho] - T[ci] > 0.5

    def sample_states(self, n, rng, kind="flowsheet"):
        m = self.hrange
        if m == 1.0:
            return self.sample_full(n, rng)[:, self.meas]
        return self.sample_full(n, rng, sd_flow=0.08 * m, sd_temp=4.0 * m,
                                sd_split=0.05 * m, sd_ua=0.05 * m)[:, self.meas]

    def nonlinearity_index(self, n=2000, seed=0, n_hist=500):
        """Curvature of the operating manifold relative to the sensor noise.

        NI: RMS distance, per reduced balance and in sensor-sigma units, of the true
        measured states from their best-fitting affine subspace of dimension d - k.
        NI_hat: the same quantity estimated from a noisy history alone, using the
        sensor sigmas: in sigma-scaled coordinates the noise adds the identity to the
        covariance, so NI_hat^2 = mean of its k smallest eigenvalues minus 1."""
        rng = np.random.default_rng(seed)
        X = self.sample_states(n, rng)
        k = self.k_mf
        Z = X / self.sigma
        ev = np.sort(safe_eigh(np.cov(Z.T), values_only=True))
        ni = float(np.sqrt(max(ev[:k].mean(), 0.0)))
        Y = X[:n_hist] + rng.normal(size=(n_hist, X.shape[1])) * self.sigma
        evy = np.sort(safe_eigh(np.cov((Y / self.sigma).T), values_only=True))
        ni_hat = float(np.sqrt(max(evy[:k].mean() - 1.0, 0.0)))
        return ni, ni_hat


def make_system(spec: dict, rng):
    if spec["gen"] == "mixsplit":
        return MixerSplitter()
    if spec["gen"] == "hen":
        return HeatExchangerNetwork(spec.get("hrange", 1.0), spec.get("known", "all"))
    return LinearNetwork(spec["S"], rng)


# ---------------------------------------------------------------------------
# Measurement noise and gross errors
# ---------------------------------------------------------------------------

_SKEW_ALPHA = 5.0


def noise(X, sigma, kind, rng):
    """Zero-mean noise with standard deviation sigma (per column).

    Returns (E, V): the noise and its per-entry true variance (for the oracle).
    """
    n, d = X.shape
    if kind == "gauss":
        E = rng.normal(size=(n, d)) * sigma
        V = np.broadcast_to(sigma ** 2, (n, d)).copy()
    elif kind == "hetero":           # 2 % of the current reading
        s = 0.02 * np.abs(X)
        E = rng.normal(size=(n, d)) * s
        V = s ** 2
    elif kind == "t3":
        E = rng.standard_t(3, size=(n, d)) / math.sqrt(3.0) * sigma
        V = np.broadcast_to(sigma ** 2, (n, d)).copy()
    elif kind == "skew":
        a = _SKEW_ALPHA
        dlt = a / math.sqrt(1 + a * a)
        mu = dlt * math.sqrt(2 / math.pi)
        sd = math.sqrt(1 - 2 * dlt * dlt / math.pi)
        Z = stats.skewnorm.rvs(a, size=(n, d), random_state=rng)
        E = (Z - mu) / sd * sigma
        V = np.broadcast_to(sigma ** 2, (n, d)).copy()
    elif kind == "contam":          # Tjoa-Biegler contaminated normal
        big = rng.random((n, d)) < 0.10
        E = rng.normal(size=(n, d)) * sigma * np.where(big, 10.0, 1.0)
        V = np.broadcast_to(sigma ** 2 * (0.9 + 0.1 * 100.0), (n, d)).copy()
    else:
        raise ValueError(kind)
    return E, V


# ---------------------------------------------------------------------------
# Conditional distributions (histograms) from the backends
# ---------------------------------------------------------------------------


def safe_eigh(M, values_only=False):
    """np.linalg.eigh with a fallback for non-finite or ill-conditioned input:
    non-finite entries are zeroed and a tiny diagonal jitter is added.
    Identical to eigh whenever eigh succeeds."""
    try:
        return np.linalg.eigvalsh(M) if values_only else np.linalg.eigh(M)
    except np.linalg.LinAlgError:
        Mf = np.nan_to_num(0.5 * (M + M.T), nan=0.0, posinf=0.0, neginf=0.0)
        scale = max(np.abs(np.diag(Mf)).max(), 1e-300)
        Mf = Mf + 1e-12 * scale * np.eye(len(Mf))
        return np.linalg.eigvalsh(Mf) if values_only else np.linalg.eigh(Mf)


class Hist:
    """Discretized predictive densities: shared borders (B+1,), probs (n, B)."""

    def __init__(self, borders, probs, mean=None):
        self._mean = None if mean is None else np.asarray(mean, dtype=np.float64)
        self.b = np.asarray(borders, dtype=np.float64)
        p = np.asarray(probs, dtype=np.float64)
        # a row with non-finite probabilities (seen with extreme queries) is
        # marked invalid and replaced by a harmless placeholder
        self.bad = ~np.isfinite(p).all(axis=1) | ~(p.sum(axis=1) > 0)
        if self.bad.any():
            p = np.where(np.isfinite(p) & (p > 0), p, 0.0)
            p[self.bad] = 1.0
        self.p = p / p.sum(axis=1, keepdims=True)
        self.w = np.diff(self.b)
        self.mid = 0.5 * (self.b[:-1] + self.b[1:])

    def head(self, m):
        """The first m rows as a new distribution object."""
        sub = Hist(self.b, self.p[:m], None if self._mean is None else self._mean[:m])
        sub.bad = self.bad[:m]
        return sub

    def mean(self):
        # TabPFN's own mean accounts for the half-normal tail buckets exactly
        return self._mean if self._mean is not None else self.p @ self.mid

    def moments(self):
        m = self.mean()
        dev = self.mid[None, :] - m[:, None]
        var = (self.p * (dev ** 2 + self.w[None, :] ** 2 / 12)).sum(1)
        m3 = (self.p * dev ** 3).sum(1)
        m4 = (self.p * dev ** 4).sum(1)
        sd = np.sqrt(np.maximum(var, 1e-300))
        return m, var, m3 / sd ** 3, m4 / var ** 2 - 3.0

    def cdf(self, y):
        y = np.asarray(y, float)
        cp = np.concatenate([np.zeros((self.p.shape[0], 1)), np.cumsum(self.p, 1)], 1)
        k = np.clip(np.searchsorted(self.b, y) - 1, 0, len(self.w) - 1)
        rows = np.arange(len(y))
        share = np.clip((y - self.b[k]) / self.w[k], 0, 1)
        F = cp[rows, k] + self.p[rows, k] * share
        F = np.where(y <= self.b[0], 0.0, np.where(y >= self.b[-1], 1.0, F))
        return F

    def pdf(self, y):
        y = np.asarray(y, float)
        k = np.clip(np.searchsorted(self.b, y) - 1, 0, len(self.w) - 1)
        rows = np.arange(len(y))
        f = self.p[rows, k] / self.w[k]
        inside = (y > self.b[0]) & (y < self.b[-1])
        return np.where(inside, f, 1e-300)

    def quantile(self, q):
        """Quantile per row by linear interpolation within the bucket."""
        cp = np.cumsum(self.p, 1)
        k = np.clip((cp < q).sum(1), 0, len(self.w) - 1)
        rows = np.arange(self.p.shape[0])
        before = cp[rows, k] - self.p[rows, k]
        share = np.clip((q - before) / np.maximum(self.p[rows, k], 1e-300), 0.0, 1.0)
        return self.b[k] + share * self.w[k]

    def robust(self):
        """Quantile-matched Gaussian summary and quantile-based shape measures.

        Returns median, Gaussian-equivalent scale s = (q_{.8413} - q_{.1587})/2,
        Bowley skewness, Moors excess kurtosis (0 for a Gaussian) and the
        probability mass beyond median +- 4 s (6.3e-5 for a Gaussian).
        The bar distribution's wide outer buckets carry small probability
        floors that dominate moments; quantiles are insensitive to them."""
        Q = {p: self.quantile(p) for p in (0.125, 0.1587, 0.25, 0.375, 0.5,
                                           0.625, 0.75, 0.8413, 0.875)}
        med = Q[0.5]
        s = np.maximum(0.5 * (Q[0.8413] - Q[0.1587]), 1e-300)
        iqr = np.maximum(Q[0.75] - Q[0.25], 1e-300)
        bowley = (Q[0.75] + Q[0.25] - 2 * med) / iqr
        moors = ((Q[0.875] - Q[0.625]) + (Q[0.375] - Q[0.125])) / iqr - 1.2331
        tail = self.cdf(med - 4 * s) + 1.0 - self.cdf(med + 4 * s)
        return med, s, bowley, moors, tail

    def w1_to_normal(self, m, var):
        """Wasserstein-1 distance to N(m, var) on m +- 4 sd, in units of the sd
        (truncated so that far-tail probability floors do not dominate it)."""
        cp = np.cumsum(self.p, 1)
        sd = np.sqrt(var)
        Phi = stats.norm.cdf((self.b[None, 1:] - m[:, None]) / sd[:, None])
        inside = np.abs(self.b[None, 1:] - m[:, None]) <= 4 * sd[:, None]
        return (np.abs(cp - Phi) * self.w[None, :] * inside).sum(1) / sd

    def quad_r2(self, m, var):
        """R^2 of a quadratic fit to the log-density on +-3 std."""
        out = np.empty(len(m))
        logd = np.log(np.maximum(self.p / self.w[None, :], 1e-300))
        for r in range(len(m)):
            sel = (np.abs(self.mid - m[r]) <= 3 * math.sqrt(var[r])) & (self.p[r] > 1e-7)
            if sel.sum() < 5:
                out[r] = np.nan
                continue
            xx, yy = self.mid[sel], logd[r, sel]
            coef = np.polyfit(xx - m[r], yy, 2)
            res = yy - np.polyval(coef, xx - m[r])
            tot = ((yy - yy.mean()) ** 2).sum()
            out[r] = 1 - (res ** 2).sum() / tot if tot > 0 else np.nan
        return out


class QHist(Hist):
    """Predictive distributions given as per-row quantiles (Kumo Tabular and
    TabICLv2: 999 quantiles at levels k/1000).  The CDF is piecewise linear
    between the quantiles; beyond the outermost ones it continues with Gaussian
    tails matched to the first and last ten quantiles (QHIST_TAIL=exp gives
    exponential tails instead).  Same interface as Hist."""

    def __init__(self, Q, levels):
        Q = np.asarray(Q, dtype=np.float64)
        self.lv = np.asarray(levels, dtype=np.float64)
        self.bad = ~np.isfinite(Q).all(axis=1)
        if self.bad.any():
            Q = np.where(np.isfinite(Q), Q, 0.0)
            Q[self.bad] = np.linspace(-1, 1, Q.shape[1])[None, :]
        Q = np.maximum.accumulate(Q, axis=1)
        span = np.maximum(Q[:, -1] - Q[:, 0], 1e-12)
        Q = Q + 1e-9 * span[:, None] * np.arange(Q.shape[1])[None, :] / Q.shape[1]
        self.Q = Q
        self._mean = None
        p0, p1 = self.lv[0], 1 - self.lv[-1]
        self.tl = np.maximum((Q[:, 9] - Q[:, 0]) / np.log(self.lv[9] / p0), 1e-12 * span)
        self.tu = np.maximum((Q[:, -1] - Q[:, -10]) / np.log((1 - self.lv[-10]) / p1), 1e-12 * span)
        self.gauss_tail = os.environ.get("QHIST_TAIL", "gauss") == "gauss"
        z0, z9 = stats.norm.ppf(self.lv[0]), stats.norm.ppf(self.lv[9])
        self.gl = np.maximum((Q[:, 9] - Q[:, 0]) / (z9 - z0), 1e-12 * span)
        self.gu = np.maximum((Q[:, -1] - Q[:, -10]) / (z9 - z0), 1e-12 * span)

    def head(self, m):
        sub = QHist.__new__(QHist)
        sub.Q, sub.lv, sub.bad, sub._mean = self.Q[:m], self.lv, self.bad[:m], None
        sub.tl, sub.tu = self.tl[:m], self.tu[:m]
        sub.gauss_tail, sub.gl, sub.gu = self.gauss_tail, self.gl[:m], self.gu[:m]
        return sub

    def quantile(self, q):
        lv, Q = self.lv, self.Q
        if self.gauss_tail and (q <= lv[0] or q >= lv[-1]):
            z0 = stats.norm.ppf(lv[0])
            if q <= lv[0]:
                return Q[:, 0] + self.gl * (stats.norm.ppf(q) - z0)
            return Q[:, -1] + self.gu * (stats.norm.ppf(q) + z0)
        if q <= lv[0]:
            return Q[:, 0] + self.tl * np.log(q / lv[0])
        if q >= lv[-1]:
            return Q[:, -1] - self.tu * np.log((1 - q) / (1 - lv[-1]))
        k = min(np.searchsorted(lv, q) - 1, len(lv) - 2)
        sh = (q - lv[k]) / (lv[k + 1] - lv[k])
        return Q[:, k] + sh * (Q[:, k + 1] - Q[:, k])

    def _cdf_grid(self, Y):
        """CDF at points Y of shape (n, g)."""
        Q, lv = self.Q, self.lv
        n, g = Y.shape
        F = np.empty((n, g))
        for r in range(n):
            F[r] = np.interp(Y[r], Q[r], lv)
            lo, hi = Y[r] < Q[r, 0], Y[r] > Q[r, -1]
            if self.gauss_tail:
                z0 = stats.norm.ppf(lv[0])
                F[r, lo] = stats.norm.cdf(z0 + (Y[r, lo] - Q[r, 0]) / self.gl[r])
                F[r, hi] = stats.norm.cdf(-z0 + (Y[r, hi] - Q[r, -1]) / self.gu[r])
            else:
                F[r, lo] = lv[0] * np.exp((Y[r, lo] - Q[r, 0]) / self.tl[r])
                F[r, hi] = 1 - (1 - lv[-1]) * np.exp(-(Y[r, hi] - Q[r, -1]) / self.tu[r])
        return F

    def cdf(self, y):
        return self._cdf_grid(np.asarray(y, float)[:, None])[:, 0]

    def _pdf_grid(self, Y, dp=0.01):
        """Density at Y: analytic beyond the outermost quantiles, otherwise the
        inverse slope of the quantile function over a probability window +-dp."""
        F = self._cdf_grid(Y)
        Q, lv = self.Q, self.lv
        out = np.empty_like(F)
        z0 = stats.norm.ppf(lv[0])
        for r in range(F.shape[0]):
            lo, hi = Y[r] < Q[r, 0], Y[r] > Q[r, -1]
            mid = ~(lo | hi)
            a = np.maximum(F[r, mid] - dp, lv[0])
            b = np.minimum(F[r, mid] + dp, lv[-1])
            qa = np.interp(a, lv, Q[r]); qb = np.interp(b, lv, Q[r])
            out[r, mid] = (b - a) / np.maximum(qb - qa, 1e-300)
            if self.gauss_tail:
                out[r, lo] = stats.norm.pdf(z0 + (Y[r, lo] - Q[r, 0]) / self.gl[r]) / self.gl[r]
                out[r, hi] = stats.norm.pdf(-z0 + (Y[r, hi] - Q[r, -1]) / self.gu[r]) / self.gu[r]
            else:
                out[r, lo] = F[r, lo] / self.tl[r]
                out[r, hi] = (1 - F[r, hi]) / self.tu[r]
        return np.maximum(out, 1e-300)

    def quantile_row(self, r, q):
        lv, Q = self.lv, self.Q[r]
        if self.gauss_tail and (q <= lv[0] or q >= lv[-1]):
            z0 = stats.norm.ppf(lv[0])
            if q <= lv[0]:
                return Q[0] + self.gl[r] * (stats.norm.ppf(q) - z0)
            return Q[-1] + self.gu[r] * (stats.norm.ppf(q) + z0)
        if q <= lv[0]:
            return Q[0] + self.tl[r] * np.log(q / lv[0])
        if q >= lv[-1]:
            return Q[-1] - self.tu[r] * np.log((1 - q) / (1 - lv[-1]))
        return np.interp(q, lv, Q)

    def pdf(self, y):
        return self._pdf_grid(np.asarray(y, float)[:, None])[:, 0]

    def mean(self):
        return self.Q.mean(1)

    def moments(self):
        m = self.Q.mean(1)
        dev = self.Q - m[:, None]
        var = (dev ** 2).mean(1)
        sd = np.sqrt(np.maximum(var, 1e-300))
        return m, var, (dev ** 3).mean(1) / sd ** 3, (dev ** 4).mean(1) / var ** 2 - 3.0

    def w1_to_normal(self, m, var):
        sd = np.sqrt(var)
        z = np.linspace(-4, 4, 161)
        Y = m[:, None] + sd[:, None] * z[None, :]
        F = self._cdf_grid(Y)
        return np.abs(F - stats.norm.cdf(z)[None, :]).mean(1) * 8.0

    def _logd_fit(self, centre, half, npts=21):
        z = np.linspace(-1, 1, npts)
        Y = centre[:, None] + half[:, None] * z[None, :]
        return z, np.log(np.maximum(self._pdf_grid(Y), 1e-300))

    def quad_r2(self, m, var):
        sd = np.sqrt(var)
        z, L = self._logd_fit(m, 3 * sd, 31)
        coef = np.polyfit(z, L.T, 2)
        fit = np.vander(z, 3) @ coef
        res = ((L.T - fit) ** 2).sum(0)
        tot = ((L.T - L.T.mean(0)) ** 2).sum(0)
        return np.where(tot > 0, 1 - res / np.maximum(tot, 1e-300), np.nan)


class SDMBackend:
    """Tabular foundation models of NVIDIA's structured-data-models library that
    return 999 regression quantiles: Kumo Tabular (cfg.tabpfn_version
    "kumo-small" | "kumo-medium" | "kumo-large") and TabICLv2 ("tabiclv2").
    SDM_CKPT_DIR may point to local copies of the checkpoints
    (kumo/<size>/regressor.pt, tabicl/<file>.ckpt)."""
    _models = {}

    def __init__(self, cfg, seed):
        self.cfg, self.seed = cfg, seed
        self.name = cfg.tabpfn_version

    def _model(self):
        import torch
        dev = "cuda" if (self.cfg.device in ("auto", "cuda") and torch.cuda.is_available()) else "cpu"
        key = (self.name, dev)
        if key not in SDMBackend._models:
            ck = os.environ.get("SDM_CKPT_DIR")
            if self.name.startswith("kumo"):
                import sdm.models.kumo.tabular.model as mm
                if ck:
                    mm.download_checkpoint = lambda repo_id, filename, **kw: os.path.join(ck, "kumo", filename)
                model = mm.KumoTabular(task="regression", size=self.name.split("-")[1], device=dev)
            elif self.name == "tabiclv2":
                import sdm.models.tabiclv2.model as mm
                if ck:
                    mm.download_checkpoint = lambda repo_id, filename, **kw: os.path.join(ck, "tabicl", filename)
                model = mm.TabICLv2(task="regression", device=dev)
            else:
                raise ValueError(f"unknown structured-data model {self.name}")
            SDMBackend._models[key] = model
        return SDMBackend._models[key], dev

    def _table(self, X, y=None):
        import pandas as pd, sdm
        df = pd.DataFrame(np.asarray(X, float), columns=[f"x{j}" for j in range(X.shape[1])])
        if y is not None:
            df["target"] = np.asarray(y, float)
        return sdm.TableTensor.from_pandas(df=df, stypes=sdm.infer_stypes(df), device=self.dev)

    def fit(self, X, y):
        import torch
        self.m, self.dev = self._model()
        t = self._table(X, y)
        g = torch.Generator().manual_seed(int(self.seed))
        with torch.no_grad():
            self.m.fit(x=t.drop_columns("target"), y=t[:, "target"],
                       num_estimators=self.cfg.n_estimators, generator=g)
        return self

    def predict_hist(self, Xq):
        import torch
        with torch.no_grad():
            out = self.m.predict(self._table(Xq))
        o = out.to_pandas() if hasattr(out, "to_pandas") else out
        Q = np.asarray(o, dtype=float).reshape(len(Xq), -1)
        return QHist(Q, np.arange(1, Q.shape[1] + 1) / (Q.shape[1] + 1))


class LinGaussBackend:
    """Global linear-Gaussian conditional model (smoke tests / ablation only)."""

    def __init__(self, cfg, seed):
        pass

    def fit(self, X, y):
        Xa = np.column_stack([np.ones(len(X)), X])
        self.coef, *_ = np.linalg.lstsq(Xa, y, rcond=None)
        r = y - Xa @ self.coef
        self.sd = r.std(ddof=X.shape[1] + 1)
        lo, hi = y.min() - 6 * y.std(), y.max() + 6 * y.std()
        self.borders = np.linspace(lo, hi, 2001)
        return self

    def predict_hist(self, Xq):
        mu = np.column_stack([np.ones(len(Xq)), Xq]) @ self.coef
        C = stats.norm.cdf((self.borders[None, :] - mu[:, None]) / self.sd)
        return Hist(self.borders, np.maximum(np.diff(C, axis=1), 1e-300))


class TabPFNBackend:
    """TabPFNRegressor wrapper returning the full predictive histogram."""

    def __init__(self, cfg: Config, seed: int):
        self.cfg, self.seed = cfg, seed

    def _make(self):
        from tabpfn import TabPFNRegressor
        kw = dict(n_estimators=self.cfg.n_estimators, device=self.cfg.device,
                  random_state=self.seed)
        try:
            from tabpfn.constants import ModelVersion
            return TabPFNRegressor.create_default_for_version(
                ModelVersion(self.cfg.tabpfn_version), **kw)
        except (ImportError, AttributeError, ValueError):
            return TabPFNRegressor(**kw)

    def fit(self, X, y):
        self.m = self._make()
        self.m.fit(X, y)
        return self

    def predict_hist(self, Xq):
        import torch
        out = self.m.predict(Xq, output_type="full")
        crit, logits = out["criterion"], out["logits"]
        borders = crit.borders.detach().float().cpu().numpy()
        probs = torch.softmax(logits.detach().float(), dim=-1).cpu().numpy()
        return Hist(borders, probs, mean=out["mean"])


def make_backend(cfg, seed):
    return {"tabpfn": TabPFNBackend, "lingauss": LinGaussBackend, "sdm": SDMBackend}[cfg.backend](cfg, seed)


# ---------------------------------------------------------------------------
# Local likelihood extraction
# ---------------------------------------------------------------------------


def global_conditional_scale(H):
    """Residual standard deviation of each column regressed linearly on the
    others over the history: the unit of the finite-difference step."""
    n, d = H.shape
    out = np.empty(d)
    for i in range(d):
        Xa = np.column_stack([np.ones(n), np.delete(H, i, axis=1)])
        coef, *_ = np.linalg.lstsq(Xa, H[:, i], rcond=None)
        out[i] = max(np.std(H[:, i] - Xa @ coef), 1e-12 * max(H[:, i].std(), 1e-300))
    return out


def extract_gauss(H: np.ndarray, Y: np.ndarray, K=None) -> dict:
    """Backend ablation: the same local summaries from linear-Gaussian
    conditionals, fitted on the whole history (K=None) or on the K nearest
    historical rows of each observation (standardized Euclidean distance)."""
    n, d = Y.shape
    sd = H.std(axis=0)
    out = {k: np.zeros((n, d)) for k in ("mu", "var", "cdf", "pdf")}
    beta = np.zeros((n, d, d))

    def fit(Hs, i):
        m = len(Hs)
        Xa = np.column_stack([np.ones(m), np.delete(Hs, i, axis=1)])
        coef, *_ = np.linalg.lstsq(Xa, Hs[:, i], rcond=None)
        res = Hs[:, i] - Xa @ coef
        return coef, res @ res / max(m - d, 1)

    glob = None if K is not None else [fit(H, i) for i in range(d)]
    for t in range(n):
        if K is None:
            fits = glob
        else:
            dist = (((H - Y[t]) / sd) ** 2).sum(1)
            near = H[np.argsort(dist)[:K]]
            fits = [fit(near, i) for i in range(d)]
        for i, (coef, v) in enumerate(fits):
            others = [j for j in range(d) if j != i]
            nu = coef[0] + coef[1:] @ Y[t, others]
            out["mu"][t, i], out["var"][t, i] = nu, v
            z = (Y[t, i] - nu) / math.sqrt(v)
            out["cdf"][t, i] = stats.norm.cdf(z)
            out["pdf"][t, i] = stats.norm.pdf(z) / math.sqrt(v)
            beta[t, i, others] = coef[1:]
    out["beta"] = beta
    return out


def extract_local(H: np.ndarray, Y: np.ndarray, cfg: Config, seed: int, slopes: bool = True) -> dict:
    """Fit one conditional model per variable on the history H and query it
    at every test observation y (row of Y) and at y +- h_j e_j, where h_j is
    cfg.fd_step times the global conditional scale of variable j.

    Two local Gaussian summaries are returned for every conditional:
      quantile-matched (default; keys mu, var, beta): location = median,
        scale from the central quantiles, slopes from finite differences
        of the median;
      moment-matched (ablation; keys mu_mom, var_mom, beta_mom): mean,
        variance and slopes of the mean.
    Shape diagnostics, tail probabilities and densities at y_i are included.
    With slopes=False only the base queries at y are made (d query rows per
    observation instead of d(2d-1)); this suffices when the balances and the
    sensor variances are known, and the slopes beta are then zero.
    """
    n, d = Y.shape
    h = cfg.fd_step * global_conditional_scale(H)
    keys = ("mu", "var", "mu_mom", "var_mom", "kurt_mom", "bowley", "moors", "tail",
            "cdf", "pdf", "w1", "r2")
    out = {k: np.zeros((n, d)) for k in keys}
    beta = np.zeros((n, d, d))
    beta_mom = np.zeros((n, d, d))
    for i in range(d):
        others = [j for j in range(d) if j != i]
        model = make_backend(cfg, seed + i).fit(H[:, others], H[:, i])
        base = Y[:, others]
        blocks = [base]
        for k, j in enumerate(others if slopes else []):
            Zp, Zm = base.copy(), base.copy()
            Zp[:, k] += h[j]
            Zm[:, k] -= h[j]
            blocks += [Zp, Zm]
        Q = np.vstack(blocks)
        meds = np.empty(len(Q))
        means = np.empty(len(Q))
        for s0 in range(0, len(Q), cfg.chunk):
            hist = model.predict_hist(Q[s0:s0 + cfg.chunk])
            meds[s0:s0 + cfg.chunk] = np.where(hist.bad, np.nan, hist.quantile(0.5))
            means[s0:s0 + cfg.chunk] = np.where(hist.bad, np.nan, hist.mean())
            if s0 < n:  # base rows lie in the first chunk(s)
                e = min(n, s0 + cfg.chunk)
                sub = hist.head(e - s0)
                med, sc, bw, mo, tl = sub.robust()
                _, v_m, _, ku_m = sub.moments()
                yi = Y[s0:e, i]
                out["var"][s0:e, i] = np.where(sub.bad, np.nan, sc ** 2)
                out["var_mom"][s0:e, i] = v_m
                out["kurt_mom"][s0:e, i] = ku_m
                out["bowley"][s0:e, i], out["moors"][s0:e, i], out["tail"][s0:e, i] = bw, mo, tl
                out["cdf"][s0:e, i] = sub.cdf(yi)
                out["pdf"][s0:e, i] = sub.pdf(yi)
                out["w1"][s0:e, i] = sub.w1_to_normal(med, sc ** 2)
                out["r2"][s0:e, i] = sub.quad_r2(med, sc ** 2)
        out["mu"][:, i] = meds[:n]
        out["mu_mom"][:, i] = means[:n]
        for k, j in enumerate(others if slopes else []):
            lo, hi = (1 + 2 * k) * n, (2 + 2 * k) * n
            beta[:, i, j] = (meds[lo:hi] - meds[hi:hi + n]) / (2 * h[j])
            beta_mom[:, i, j] = (means[lo:hi] - means[hi:hi + n]) / (2 * h[j])
    # Conditionals with non-finite output (extreme queries) carry no usable
    # information: the reading is left uncorrected (residual 0), the scale is
    # the global conditional scale and the slopes are zero.  Counted as a
    # diagnostic; a no-op whenever the network output is finite.
    gscale = global_conditional_scale(H)
    for mk, vk, bk in (("mu", "var", beta), ("mu_mom", "var_mom", beta_mom)):
        bad = ~np.isfinite(out[mk]) | ~np.isfinite(out[vk]) | ~(out[vk] > 0)
        if mk == "mu":
            out["invalid"] = bad.copy()
        if bad.any():
            out[mk] = np.where(bad, Y, out[mk])
            out[vk] = np.where(bad, (gscale ** 2)[None, :], out[vk])
            bk[bad] = 0.0
        bk[~np.isfinite(bk)] = 0.0
    bad = out["invalid"]
    if bad.any():
        out["cdf"] = np.where(bad | ~np.isfinite(out["cdf"]), 0.5, out["cdf"])
        out["pdf"] = np.where(bad | ~np.isfinite(out["pdf"]),
                              1.0 / np.sqrt(2 * np.pi * out["var"]), out["pdf"])
    out["beta"] = beta
    out["beta_mom"] = beta_mom
    return out


def nearest_pd(L, floor):
    """Nearest symmetric positive-definite matrix in Frobenius norm (Higham 1988),
    with eigenvalues clipped at a data-based floor."""
    Ls = 0.5 * (L + L.T)
    w, V = safe_eigh(Ls)
    wc = np.maximum(w, floor)
    P = (V * wc) @ V.T
    rel = np.linalg.norm(P - L) / max(np.linalg.norm(L), 1e-300)
    return P, rel, float(wc.max() / wc.min())


def precision(var, beta, floor):
    """Local precision matrix from conditional variances and slopes.

    Returns the projected matrix, the magnitude-weighted symmetry defect
    ||a - a'||_F / ||a + a'||_F of the off-diagonal estimates a_ij = beta_ij/var_i,
    the relative size of the PD projection and the condition number."""
    Ld = 1.0 / var
    a = beta * Ld[:, None]                      # estimates of -Lambda_ij
    np.fill_diagonal(a, 0.0)
    L = -0.5 * (a + a.T)
    np.fill_diagonal(L, Ld)
    den = np.linalg.norm(a + a.T)
    delta = float(np.linalg.norm(a - a.T) / den) if den > 0 else 0.0
    P, rel, cond = nearest_pd(L, floor)
    return P, delta, float(rel), cond


# ---------------------------------------------------------------------------
# Reconciliation estimators
# ---------------------------------------------------------------------------


def wls(y, A, c, S):
    SA = S @ A.T
    return y - SA @ np.linalg.solve(A @ SA, A @ y - c)


def wls_nl(y, sysm, S, iters=50, tol=1e-10):
    """Gauss-Newton/SQP for min (y-x)' S^-1 (y-x) s.t. g(x)=0."""
    x = y.copy()
    for _ in range(iters):
        Jx = sysm.J(x)
        r = sysm.g(x) + Jx @ (y - x)
        SA = S @ Jx.T
        xn = y - SA @ np.linalg.solve(Jx @ SA, r)
        if np.linalg.norm(xn - x) <= tol * (1 + np.linalg.norm(x)):
            return xn
        x = xn
    return x


def reconcile_known(y, sysm, S):
    if hasattr(sysm, "reconcile"):          # systems with unmeasured variables
        return sysm.reconcile(y, S)
    if sysm.nonlinear:
        return wls_nl(y, sysm, S)
    return wls(y, sysm.A, sysm.c, S)


def robust_tb(y, sysm, sdiag, eta, b, iters=30):
    """Contaminated-normal IRLS (Tjoa & Biegler, 1991)."""
    x = reconcile_known(y, sysm, np.diag(sdiag))
    for _ in range(iters):
        e = (y - x) / np.sqrt(sdiag)
        p1 = (1 - eta) * stats.norm.pdf(e)
        num = p1 + eta / b ** 3 * stats.norm.pdf(e / b)
        den = p1 + eta / b * stats.norm.pdf(e / b)
        w = np.clip(num / np.maximum(den, 1e-300), 1 / b ** 2, 1.0)
        xn = reconcile_known(y, sysm, np.diag(sdiag / w))
        if np.linalg.norm(xn - x) < 1e-10 * (1 + np.linalg.norm(x)):
            return xn
        x = xn
    return x


def noise_ratio_forward(L, A, s2, floor=1e-4, ridge=1e-6):
    """Noise-to-conditional variance ratios rho_i = sigma_i^2 / s_i^2 from the
    forward identity Lambda Sigma A' = A', which follows from
    Sigma_y A' = Sigma A' (Lemma 1) and holds for any process covariance.

    The identity is linear in the noise variances and uses the precision matrix
    itself, so an error E in Lambda enters as E Sigma A' and is not amplified by
    the process variance.  In scaled form, with
    Lt = D_s Lambda D_s and At = A D_s (D_s = diag(s), rows of At normalized),
    Lt diag(rho) At' = At'.  Solved by bounded linear least squares with a very
    weak ridge on deviations of rho from their mean, which only matters in
    directions the balances cannot separate."""
    s = np.sqrt(s2)
    Lt = L * s[:, None] * s[None, :]
    At = A * s[None, :]
    At = At / np.maximum(np.linalg.norm(At, axis=1, keepdims=True), 1e-300)
    d = len(s2)
    X = np.stack([np.outer(Lt[:, j], At[:, j]).ravel() for j in range(d)], axis=1)
    b = At.T.ravel()
    if ridge > 0:
        X = np.vstack([X, np.sqrt(ridge) * (np.eye(d) - 1.0 / d)])
        b = np.concatenate([b, np.zeros(d)])
    ok = np.isfinite(X).all() and np.isfinite(b).all()
    if not ok:
        return np.full(d, 0.5)
    return np.clip(optimize.lsq_linear(X, b, bounds=(floor, 1.0)).x, floor, 1.0)


def shrinkage_from_precision(L, A, s2, floor=1e-4):
    """Inverse route (ablation, TPFN-H-inv): Almasy-Mah form A Lambda^{-1} A' = A Sigma A'.
    Exact in the population, but an error in Lambda is amplified by the process
    variance once eps * (1 + kappa) approaches one.

    Because A N = 0 for every direction N of process variation,
    A Lambda^{-1} A' = A Sigma_y A' = A Sigma A' holds exactly.  Diagonal Sigma
    is then identified by non-negative least squares on the upper triangle
    (a local version of the Almasy-Mah indirect method).  The unknowns are
    parameterized as sigma_i^2 = rho_i s_i^2 so that the problem is scale-free.
    Identifiable when k(k+1)/2 >= d and every variable enters a balance.
    """
    C = A @ np.linalg.solve(L, A.T)
    k, d = A.shape
    iu = np.triu_indices(k)
    X = np.array([A[iu[0], i] * A[iu[1], i] * s2[i] for i in range(d)]).T
    scale = np.sqrt(np.abs(np.diag(C)))
    wrow = 1.0 / np.maximum(scale[iu[0]] * scale[iu[1]], 1e-300)
    rho, _ = optimize.nnls(X * wrow[:, None], C[iu] * wrow)
    return np.clip(rho, floor, 1.0)


def posterior_mean(y, r, rho):
    """Local-Gaussian posterior mean in conditional-residual form:
    x = y - Sigma Lambda (y - mu) = y - Sigma D r; for diagonal Sigma,
    x_i = y_i - (sigma_i^2 / s_i^2) r_i."""
    return y - rho * r


def tpfn_hybrid(y, r, s2, rho, sysm):
    """Posterior mean followed by exact projection onto the known balances."""
    xt = posterior_mean(y, r, rho)
    return reconcile_known(xt, sysm, np.diag(rho * s2))


def contamination_prob(y, mu, var, pdf, eta, b, rho):
    """pi_i: posterior probability that y_i is contaminated, with the TabPFN
    conditional density as inlier model and, as outlier model, the Gaussian
    whose noise variance is inflated b^2-fold: N(mu_i, s_i^2 (1 + (b^2-1) rho_i))."""
    h = stats.norm.pdf(y, mu, np.sqrt(var * (1.0 + (b * b - 1.0) * rho)))
    return eta * h / (eta * h + (1 - eta) * np.maximum(pdf, 1e-300))


def tpfn_robust(y, r, s2, rho, pi, b, sysm):
    """Distribution-aware robust variant, one-step (non-iterated).

    Under the contaminated model the expected noise precision of sensor i is
    (1 - pi_i) + pi_i / b^2 (the EM / IRLS weight of Tjoa & Biegler, 1991),
    so its noise variance is inflated by f_i = 1 / ((1 - pi_i) + pi_i / b^2).
    The prior (posterior-mean) step is skipped for this variant: a gross error
    in y_j contaminates the conditional means of its neighbours, whereas the
    weighted projection confines the correction to the suspect sensor."""
    f = 1.0 / ((1 - pi) + pi / (b * b))
    return reconcile_known(y, sysm, np.diag(rho * s2 * f))


def learned_constraints(L, k):
    """Top-k eigenvectors of the diagonally scaled precision = learned balances."""
    D = np.diag(L).copy()
    Ds = 1 / np.sqrt(D)
    Ls = Ds[:, None] * L * Ds[None, :]
    w, V = safe_eigh(Ls)
    order = np.argsort(w)[::-1]
    Ahat = V[:, order[:k]].T * np.sqrt(D)[None, :]
    return Ahat, w[order]


def model_free(y, r, s2, L, k, rho=None):
    """Model-free reconciliation: learned balances, locally identified
    noise variances (unless given), posterior mean, projection onto the learned
    tangent plane."""
    Ahat, w = learned_constraints(L, k)
    if rho is None:
        rho = noise_ratio_forward(L, Ahat, s2)
    xt = posterior_mean(y, r, rho)
    D = np.diag(L)
    m = y - np.linalg.solve(L, D * r)
    return wls(xt, Ahat, Ahat @ m, np.diag(rho * s2)), Ahat, w


def count_k(w_desc):
    """Number of balances: eigenvalues of the unit-diagonal scaled precision
    above one (trace = d, so the mean eigenvalue is one; process directions
    fall below it, balance directions rise above it) -- the analogue of
    Kaiser's eigenvalue-one rule applied to the precision matrix."""
    d = len(w_desc)
    return int(np.clip((w_desc > 1.0).sum(), 1, d - 1))


def scaled_angle(A1, A2, sigma):
    """Largest principal angle (degrees) between the row spaces of A1 and A2,
    computed in noise-scaled coordinates (columns multiplied by sigma)."""
    return float(np.degrees(linalg.subspace_angles((A1 * sigma).T, (A2 * sigma).T).max()))


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------


def _robust_cov(R):
    """Gnanadesikan-Kettenring pairwise robust covariance with MAD scales."""
    def mad(v):
        return 1.4826 * np.median(np.abs(v - np.median(v)))
    m = R.shape[1]
    sc = np.array([max(mad(R[:, a]), 1e-300) for a in range(m)])
    Z = R / sc
    C = np.empty((m, m))
    for a in range(m):
        C[a, a] = sc[a] ** 2
        for b in range(a + 1, m):
            c = (mad(Z[:, a] + Z[:, b]) ** 2 - mad(Z[:, a] - Z[:, b]) ** 2) / 4
            C[a, b] = C[b, a] = c * sc[a] * sc[b]
    return C


def almasy_mah(H, sysm, robust=False):
    """Indirect estimate of diagonal noise variances from constraint residuals
    (Almasy & Mah, 1984); robust=True uses a robust residual covariance."""
    xm = np.median(H, 0) if robust else H.mean(0)
    Jm = sysm.J(xm)
    R = np.array([sysm.g(x) for x in H])
    Cr = _robust_cov(R) if robust else np.cov(R.T)
    m, d = Jm.shape
    iu = np.triu_indices(m)
    M = np.array([Jm[iu[0], i] * Jm[iu[1], i] for i in range(d)]).T
    s, _ = optimize.nnls(M, Cr[iu])
    # NNLS returns exact zeros for variances the residual covariance cannot
    # support; they are replaced by the median of the positive estimates, the
    # neutral choice when the data carry no information on that sensor.
    pos = s[s > 0]
    fill = np.median(pos) if len(pos) else 1.0
    return np.where(s > 0, s, fill)


def ipca(H, k, iters=50, fixed_s=None):
    """Iterative PCA model identification (Narasimhan & Shah, 2008).
    With fixed_s (known noise variances) a single scaled PCA step is taken."""
    n, d = H.shape
    xm = H.mean(0)
    Z = H - xm
    Sy = Z.T @ Z / n
    s = Z.var(0) * 1e-2 if fixed_s is None else np.asarray(fixed_s, float)
    A = None
    for _ in range(1 if fixed_s is not None else iters):
        Si = 1 / np.sqrt(s)
        Ss = Si[:, None] * Sy * Si[None, :]
        w, V = safe_eigh(Ss)
        A = V[:, :k].T * Si[None, :]
        if fixed_s is not None:
            break
        Rr = Z @ A.T
        Cr = Rr.T @ Rr / n

        def nll(logs):
            M = (A * np.exp(logs)[None, :]) @ A.T
            sign, ld = np.linalg.slogdet(M)
            return ld + np.trace(np.linalg.solve(M, Cr)) if sign > 0 else 1e30

        res = optimize.minimize(nll, np.log(s), method="L-BFGS-B")
        s_new = np.exp(res.x)
        if np.max(np.abs(np.log(s_new / s))) < 1e-4:
            s = s_new
            break
        s = s_new
    return A, A @ xm, s


def sidak(alpha, d):
    return 1 - (1 - alpha) ** (1 / d)


def measurement_test(y, A, c, S, alpha):
    """Measurement test (Mah & Tamhane, 1982), Sidak-adjusted."""
    SA = S @ A.T
    Minv = np.linalg.inv(A @ SA)
    a = SA @ (Minv @ (A @ y - c))
    V = SA @ Minv @ SA.T
    dv = np.diag(V)
    z = np.where(dv > 1e-14 * dv.max(), np.abs(a) / np.sqrt(np.maximum(dv, 1e-300)), 0.0)
    crit = stats.norm.ppf(1 - sidak(alpha, len(y)) / 2)
    return bool(z.max() > crit), int(np.argmax(z))


def tail_test(cdf_row, z_row, alpha):
    """Model-free tail test: detection by the conditional CDFs,
    Sidak-adjusted like the MT; localization by the largest standardized
    conditional residual |r_i|/s_i, which does not saturate at the
    probability floor of the bar distribution."""
    p = 2 * np.minimum(cdf_row, 1 - cdf_row)
    return bool(p.min() < sidak(alpha, len(p))), int(np.argmax(np.abs(z_row)))


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------

CODE_VERSION = "2026-10-19"   # enters the run keys: unchanged, so E1-E8 runs stay valid
# E9 (heat-exchanger network over a widening operating range) was added on
# 2026-10-24 without changing any E1-E8 data, estimator or run key; the
# thermodynamic example (E10) of revision 2026-10-24-E9E10 was removed on 2026-10-28.
CODE_REVISION = "2026-11-06"
N_HIST_MAX = 2000
ETA_MIS, B_MIS = 0.05, 5.0       # misspecified robust tuning (sensitivity)


def k_nearest(n_hist, d):
    """Neighbourhood size of the local linear-Gaussian backend."""
    return int(min(n_hist, max(4 * d, n_hist // 4)))


def run_key(spec, cfg, rep):
    spec = {k: v for k, v in spec.items() if k != "reps"}
    s = json.dumps({**spec, "rep": rep, "backend": cfg.backend, "v": cfg.tabpfn_version,
                    "n_est": cfg.n_estimators, "n_test": cfg.n_test, "mode": cfg.mode,
                    "n_hist": spec.get("n_hist", cfg.n_hist), "seed": cfg.seed,
                    "fd": spec.get("fd_step", cfg.fd_step), "eta": cfg.eta, "b": cfg.b,
                    "alpha": cfg.alpha, "code": CODE_VERSION}, sort_keys=True)
    return hashlib.sha1(s.encode()).hexdigest()[:16]



def _cached_extract(H, Y, cfg, seed):
    """extract_local with an optional on-disk cache (EXTRACT_CACHE_DIR).  The
    configurations of one E9 replicate that differ only in the known balances
    share their data, so their extraction is computed once."""
    cdir = os.environ.get("EXTRACT_CACHE_DIR")
    if not cdir:
        return extract_local(H, Y, cfg, seed)
    h = hashlib.sha1()
    for a in (H, Y):
        h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
    h.update(json.dumps([cfg.backend, cfg.tabpfn_version, cfg.n_estimators, cfg.fd_step, int(seed),
                         CODE_VERSION, os.environ.get("QHIST_TAIL", "gauss")]).encode())
    path = os.path.join(cdir, h.hexdigest()[:20] + ".pkl")
    if os.path.exists(path):
        import pickle
        with open(path, "rb") as f:
            return pickle.load(f)
    out = extract_local(H, Y, cfg, seed)
    os.makedirs(cdir, exist_ok=True)
    import pickle
    with open(path + ".tmp", "wb") as f:
        pickle.dump(out, f)
    os.replace(path + ".tmp", path)
    return out

def one_run(spec: dict, cfg: Config, rep: int) -> dict:
    """spec keys: gen ("gauss_state"|"flowsheet"|"mixsplit"), S, noise,
    n_hist, ge (gross-error magnitude in sigma, 0 = none), fd_step,
    noisevar ("identify" (default) | "spec": nominal sensor variances given).

    Data are seeded without n_hist and fd_step, so E6 uses nested histories
    and E7 uses exactly the data of the E2 heteroscedastic runs (paired)."""
    # data seeds ignore n_hist and fd_step (nested histories, paired E7) and, for E9,
    # the balance knowledge and replicate count (same data with full and partial balances)
    base = {k: v for k, v in spec.items() if k not in ("n_hist", "fd_step", "known", "reps")}
    seed = cfg.seed + 7919 * rep + int(hashlib.sha1(json.dumps(base, sort_keys=True)
                                                    .encode()).hexdigest()[:6], 16)
    rng_h, rng_t, rng_g = (np.random.default_rng(seed + i) for i in range(3))
    sysm = make_system(spec, np.random.default_rng(1000 + rep))
    kind = "gauss_state" if spec["gen"] == "gauss_state" else "flowsheet"
    n_hist = spec.get("n_hist", cfg.n_hist)
    Xh_all = sysm.sample_states(max(N_HIST_MAX, n_hist), rng_h, kind)
    # benchmark standard deviations where the system defines them, otherwise 2% of the mean
    sigma = sysm.sigma.copy() if hasattr(sysm, "sigma") else 0.02 * Xh_all.mean(0)
    Eh_all, _ = noise(Xh_all, sigma, spec["noise"], rng_h)
    Xh, H = Xh_all[:n_hist], (Xh_all + Eh_all)[:n_hist]
    Xt = sysm.sample_states(cfg.n_test, rng_t, kind)
    Et, Vt = noise(Xt, sigma, spec["noise"], rng_t)
    Y = Xt + Et
    d = Y.shape[1]
    ge = spec.get("ge", 0)
    faulty = np.full(cfg.n_test, -1)
    if ge > 0:
        idx = rng_g.random(cfg.n_test) < 0.5
        faulty[idx] = rng_g.integers(0, d, idx.sum())
        for t in np.where(idx)[0]:
            j = faulty[t]
            Y[t, j] += rng_g.choice([-1, 1]) * ge * sigma[j]
    # number of balances of the complete physics: what the model-free methods must find
    k_true = getattr(sysm, "k_mf", sysm.k) if sysm.nonlinear else int(np.linalg.matrix_rank(sysm.A))
    sys_eval = getattr(sysm, "full", sysm)    # complete physics, for angles and violations
    use_spec = spec.get("noisevar", "identify") == "spec"

    local_cfg = Config(**{**asdict(cfg), "fd_step": spec.get("fd_step", cfg.fd_step)})
    t0 = time.time()
    loc = _cached_extract(H, Y, local_cfg, seed)
    t_extract = time.time() - t0
    t0 = time.time()
    gauss = {"GLG": extract_gauss(H, Y, None), "KNN": extract_gauss(H, Y, k_nearest(n_hist, d))}
    t_gauss = time.time() - t0
    # data-based floor for the eigenvalues of a precision matrix
    floor = 1.0 / safe_eigh(np.cov(H.T), values_only=True).max()

    t0 = time.time()
    if use_spec:                       # nominal sensor variances for every method
        s_am = s_rob = sigma ** 2
        A_ip, c_ip, s_ip = ipca(H, k_true, fixed_s=sigma ** 2)
    else:
        s_am = almasy_mah(H, sysm)
        s_rob = almasy_mah(H, sysm, robust=True)
        A_ip, c_ip, s_ip = ipca(H, k_true)
    t_ipca = time.time() - t0
    Scov = np.cov(H.T)
    bayes = spec["gen"] == "gauss_state"
    if bayes:                          # exact posterior mean (known prior and noise)
        x0 = sysm.sample_states(1, np.random.default_rng(0), "base")[0]
        Nb = linalg.null_space(sysm.A)
        tau2 = (0.10 * x0.mean()) ** 2
        Lam_true = np.linalg.inv(tau2 * Nb @ Nb.T + np.diag(sigma ** 2))
        Sx = tau2 * Nb @ Nb.T
    else:
        Sx = np.cov(Xh_all.T)
    # process-to-noise ratios: per stream, and kappa = lambda_max of the whitened
    # process covariance, which governs the conditioning of the inverse route
    pnr = np.diag(Sx) / sigma ** 2
    kappa = float(safe_eigh(Sx / np.outer(sigma, sigma), values_only=True).max())

    methods = ["WLS-oracle", "WLS-AM", "WLS-cov", "Robust-TB", "Robust-TB-mis",
               "TPFN-H", "TPFN-HR", "TPFN-HR-mis", "TPFN-H-inv",
               "TPFN-post", "TPFN-proj", "TPFN-glob", "TPFN-Linv", "TPFN-H-mom",
               "GLG-H", "KNN-H", "IPCA", "TPFN-MF", "TPFN-MF-khat", "GLG-MF", "KNN-MF"]
    methods += ["Bayes-oracle"] if bayes else []
    est = {m: np.zeros_like(Y) for m in methods}
    ged = {m: [] for m in ("MT-oracle", "MT-AM", "Tail-TPFN", "Tail-GLG")}
    rec = {k: [] for k in ("delta", "pdproj", "cond", "khat", "angle", "angle_ip", "angle_glg",
                           "eps", "delta_mom", "eps_mom", "kl", "kl_mom",
                           "eps_GLG", "eps_KNN", "delta_GLG", "eps_inv", "eps_lam", "khat_val")}
    t_est = 0.0
    for t in range(cfg.n_test):
        y = Y[t]
        Jy = sysm.J(y)
        cy = Jy @ y - sysm.g(y)
        S_or = np.diag(Vt[t])
        # ---- TabPFN conditionals, quantile-matched
        t1 = time.time()
        s2 = loc["var"][t]
        r = y - loc["mu"][t]
        L, dlt, prj, cnd = precision(s2, loc["beta"][t], floor)
        rho = np.clip(sigma ** 2 / s2, 1e-4, 1.0) if use_spec else noise_ratio_forward(L, Jy, s2)
        est["TPFN-H"][t] = tpfn_hybrid(y, r, s2, rho, sysm)
        t_est += time.time() - t1
        # ablation: the same estimator with the inverse (Almasy-Mah) route
        rho_inv = rho if use_spec else shrinkage_from_precision(L, Jy, s2)
        est["TPFN-H-inv"][t] = tpfn_hybrid(y, r, s2, rho_inv, sysm)
        rec["eps_inv"].append(np.median(np.abs(np.log(rho_inv * s2 / Vt[t]))))
        if bayes:
            # whitened error of the reconstructed precision (benchmark only)
            rec["eps_lam"].append(np.linalg.norm(sigma[:, None] * (L - Lam_true) * sigma[None, :], 2))
        rec["delta"].append(dlt)
        rec["pdproj"].append(prj)
        rec["cond"].append(cnd)
        rec["eps"].append(np.median(np.abs(np.log(rho * s2 / Vt[t]))))
        for name, eta, b in (("TPFN-HR", cfg.eta, cfg.b), ("TPFN-HR-mis", ETA_MIS, B_MIS)):
            pi = contamination_prob(y, loc["mu"][t], s2, loc["pdf"][t], eta, b, rho)
            est[name][t] = tpfn_robust(y, r, s2, rho, pi, b, sysm)
        # baselines with known balances
        est["WLS-oracle"][t] = reconcile_known(y, sysm, S_or)
        est["WLS-AM"][t] = reconcile_known(y, sysm, np.diag(s_am))
        est["WLS-cov"][t] = reconcile_known(y, sysm, Scov)
        est["Robust-TB"][t] = robust_tb(y, sysm, s_rob, cfg.eta, cfg.b)
        est["Robust-TB-mis"][t] = robust_tb(y, sysm, s_rob, ETA_MIS, B_MIS)
        if bayes:
            est["Bayes-oracle"][t] = y - (sigma ** 2) * (Lam_true @ (y - x0))
        # component ablations
        est["TPFN-post"][t] = posterior_mean(y, r, rho)
        est["TPFN-proj"][t] = reconcile_known(y, sysm, np.diag(rho * s2))
        est["TPFN-glob"][t] = tpfn_hybrid(y, r, s2, np.minimum(s_am / s2, 1.0), sysm)
        est["TPFN-Linv"][t] = reconcile_known(y, sysm, np.linalg.inv(L))
        # extraction ablation: moment-matched conditionals
        s2m = loc["var_mom"][t]
        Lm, dlt_m, _, _ = precision(s2m, loc["beta_mom"][t], floor)
        rm = y - loc["mu_mom"][t]
        rho_m = np.clip(sigma ** 2 / s2m, 1e-4, 1.0) if use_spec else noise_ratio_forward(Lm, Jy, s2m)
        rec["delta_mom"].append(dlt_m)
        rec["eps_mom"].append(np.median(np.abs(np.log(rho_m * s2m / Vt[t]))))
        est["TPFN-H-mom"][t] = tpfn_hybrid(y, rm, s2m, rho_m, sysm)
        # backend ablation: linear-Gaussian conditionals, global and local
        for name, ex in gauss.items():
            s2g = ex["var"][t]
            rg = y - ex["mu"][t]
            Lg, dg, _, _ = precision(s2g, ex["beta"][t], floor)
            rho_g = np.clip(sigma ** 2 / s2g, 1e-4, 1.0) if use_spec else noise_ratio_forward(Lg, Jy, s2g)
            rec[f"eps_{name}"].append(np.median(np.abs(np.log(rho_g * s2g / Vt[t]))))
            est[f"{name}-H"][t] = tpfn_hybrid(y, rg, s2g, rho_g, sysm)
            xmf_g, Ahat_g, _ = model_free(y, rg, s2g, Lg, k_true, rho_g if use_spec else None)
            est[f"{name}-MF"][t] = xmf_g
            if name == "GLG":
                rec["delta_GLG"].append(dg)
                rec["angle_glg"].append(scaled_angle(Ahat_g, sys_eval.J(Xt[t]), sigma))
        # model-free
        est["IPCA"][t] = wls(y, A_ip, c_ip, np.diag(s_ip))
        rho_mf = rho if use_spec else None
        xmf, Ahat, w = model_free(y, r, s2, L, k_true, rho_mf)
        est["TPFN-MF"][t] = xmf
        kh = count_k(w)
        rec["khat"].append(kh == k_true)
        rec["khat_val"].append(kh)
        est["TPFN-MF-khat"][t] = model_free(y, r, s2, L, kh, rho_mf)[0]
        Jt = sys_eval.J(Xt[t])
        rec["angle"].append(scaled_angle(Ahat, Jt, sigma))
        rec["angle_ip"].append(scaled_angle(A_ip, Jt, sigma))
        # gross-error tests (linearized at y for the nonlinear system)
        ged["MT-oracle"].append(measurement_test(y, Jy, cy, S_or, cfg.alpha))
        ged["MT-AM"].append(measurement_test(y, Jy, cy, np.diag(s_am), cfg.alpha))
        ged["Tail-TPFN"].append(tail_test(loc["cdf"][t], r / np.sqrt(s2), cfg.alpha))
        ged["Tail-GLG"].append(tail_test(gauss["GLG"]["cdf"][t],
                                         (y - gauss["GLG"]["mu"][t]) / np.sqrt(gauss["GLG"]["var"][t]),
                                         cfg.alpha))
        if bayes and spec["noise"] == "gauss":
            rec["kl"].append(gauss_kl_true(sysm, sigma, L, y, loc["mu"][t]))
            rec["kl_mom"].append(gauss_kl_true(sysm, sigma, Lm, y, loc["mu_mom"][t]))

    # ---- metrics
    clean = faulty < 0
    ci = np.where(clean)[0]
    wsc = 1 / sigma
    res = {"spec": spec, "rep": rep, "d": d, "k": k_true, "t_extract": t_extract,
           "t_extract_obs": t_extract / cfg.n_test, "t_gauss_obs": t_gauss / cfg.n_test,
           "t_ipca": t_ipca, "t_est_obs": t_est / cfg.n_test,
           "n_clean": int(clean.sum()), "n_ge": int((~clean).sum())}
    raw2 = ((Y - Xt) * wsc) ** 2
    raw_c = raw2[clean].sum()
    red = getattr(sysm, "redundant", None)
    raw_g = (((Y - Xt) * wsc) ** 2)[~clean].sum() if (~clean).any() else np.nan
    G_raw = np.array([sysm.g(Y[t]) for t in ci])
    rms_raw = np.sqrt(np.mean(G_raw ** 2, axis=0))
    if sys_eval is not sysm:
        rms_raw_full = np.sqrt(np.mean(np.array([sys_eval.g(Y[t]) for t in ci]) ** 2, axis=0))
    for m, Xe in est.items():
        e2 = (((Xe - Xt) * wsc) ** 2)
        res[f"{m}/ERR"] = float(e2[clean].sum() / raw_c)
        if (~clean).any():
            res[f"{m}/ERRge"] = float(e2[~clean].sum() / raw_g)
        if red is not None:            # redundant and non-redundant measured variables
            for tag, cols in (("red", red), ("nonred", ~red)):
                res[f"{m}/ERR_{tag}"] = float(e2[clean][:, cols].sum() / raw2[clean][:, cols].sum())
        G = np.array([sysm.g(Xe[t]) for t in ci])
        # per-balance RMS relative to the raw measurements, averaged over balances
        res[f"{m}/VIOL"] = float(np.mean(np.sqrt(np.mean(G ** 2, axis=0)) / rms_raw))
        if sys_eval is not sysm:       # violation of the complete physics (partial knowledge)
            Gf = np.array([sys_eval.g(Xe[t]) for t in ci])
            res[f"{m}/VIOLfull"] = float(np.mean(np.sqrt(np.mean(Gf ** 2, axis=0)) / rms_raw_full))
    for m, lst in ged.items():
        flags = np.array([f for f, _ in lst])
        locs = np.array([l for _, l in lst])
        res[f"{m}/FA"] = float(flags[clean].mean())
        if (~clean).any():
            res[f"{m}/POWER"] = float(flags[~clean].mean())
            res[f"{m}/LOC"] = float((flags & (locs == faulty))[~clean].mean())
            if red is not None:        # faults on redundant and on non-redundant sensors
                fr = np.where(faulty >= 0, red[np.maximum(faulty, 0)], False)
                for tag, sel in (("red", fr), ("nonred", (~clean) & ~fr)):
                    if sel.any():
                        res[f"{m}/POWER_{tag}"] = float(flags[sel].mean())
                        res[f"{m}/LOC_{tag}"] = float((flags & (locs == faulty))[sel].mean())

    def med(key):
        return float(np.median(np.array(rec[key], float)[clean]))

    for key in ("delta", "pdproj", "cond", "delta_mom", "delta_GLG"):
        res[f"diag/{key}"] = med(key)
    res["diag/noisevar_logerr"] = med("eps")
    res["diag/noisevar_logerr_mom"] = med("eps_mom")
    res["diag/noisevar_logerr_GLG"] = med("eps_GLG")
    res["diag/noisevar_logerr_KNN"] = med("eps_KNN")
    res["diag/noisevar_logerr_inv"] = med("eps_inv")
    if rec["eps_lam"]:
        res["diag/eps_lam"] = med("eps_lam")
    res["diag/khat_acc"] = float(np.mean(np.array(rec["khat"])[clean]))
    res["diag/khat_med"] = float(np.median(np.array(rec["khat_val"])[clean]))
    res["TPFN-MF/ANGLE"] = med("angle")
    res["IPCA/ANGLE"] = med("angle_ip")
    res["GLG-MF/ANGLE"] = med("angle_glg")
    bw, mo, tl = loc["bowley"][clean], loc["moors"][clean], loc["tail"][clean]
    res["diag/abs_bowley"] = float(np.median(np.abs(bw)))
    res["diag/moors"] = float(np.median(mo))
    res["diag/tail"] = float(np.median(tl))
    res["diag/kurt_mom"] = float(np.median(loc["kurt_mom"][clean]))
    res["diag/w1"] = float(np.median(loc["w1"][clean]))
    res["diag/r2"] = float(np.nanmedian(loc["r2"][clean]))
    res["diag/var_ratio_mom"] = float(np.median((loc["var_mom"] / loc["var"])[clean]))
    res["diag/invalid_frac"] = float(np.mean(loc["invalid"]))
    # calibration of the conditionals on the observations themselves (plant-usable)
    F = loc["cdf"][clean].ravel()
    res["diag/pit_ks"] = float(stats.kstest(F, "uniform").statistic)
    res["diag/cov90"] = float(np.mean((F > 0.05) & (F < 0.95)))
    if rec["kl"]:
        res["diag/kl"] = med("kl")
        res["diag/kl_mom"] = med("kl_mom")
    res["pnr_med"] = float(np.median(pnr))
    res["pnr_max"] = float(np.max(pnr))
    res["kappa"] = kappa
    return res


def gauss_kl_true(sysm, sigma, L, y, mu):
    """KL( true local Gaussian || reconstructed local Gaussian ) for the
    linear-Gaussian generator, where the true joint of y is exactly Gaussian."""
    x0 = sysm.sample_states(1, np.random.default_rng(0), "base")[0]
    N = linalg.null_space(sysm.A)
    tau = 0.10 * x0.mean()
    Sig = tau ** 2 * N @ N.T + np.diag(sigma ** 2)
    D = np.diag(L)
    Linv = np.linalg.inv(L)
    m = y - Linv @ (D * (y - mu))
    d = len(y)
    dm = m - x0
    _, ld_true = np.linalg.slogdet(Sig)
    _, ld_L = np.linalg.slogdet(L)
    return float(0.5 * (np.trace(L @ Sig) + dm @ L @ dm - d - ld_true - ld_L))


# ---------------------------------------------------------------------------
# Experiment design
# ---------------------------------------------------------------------------


E7_STEPS = (0.5, 2.0)


def experiment_specs(cfg: Config) -> dict:
    quick = cfg.mode == "quick"
    E = {}
    E["E1"] = [{"gen": "gauss_state", "S": S, "noise": "gauss"} for S in (8, 16, 24)]
    E["E2"] = [{"gen": "flowsheet", "S": 16, "noise": nz}
               for nz in ("gauss", "hetero", "t3", "skew", "contam")]
    E["E3"] = [{"gen": "flowsheet", "S": 16, "noise": "gauss", "ge": g} for g in (3, 5, 10)]
    # E4 violates the identifiability condition (symmetric splitter
    # outlets; feed concentrations entering a single balance), so all methods
    # receive the nominal sensor variances there.
    E["E4"] = [{"gen": "mixsplit", "S": 14, "noise": nz, "noisevar": "spec"} for nz in ("gauss", "hetero")]
    sizes = (100, 250, 1000) if quick else (50, 100, 250, 1000, 2000)
    E["E6"] = [{"gen": "flowsheet", "S": 16, "noise": "gauss", "n_hist": n} for n in sizes]
    E["E7"] = [{"gen": "flowsheet", "S": 16, "noise": "hetero", "fd_step": h} for h in E7_STEPS]
    # E8: heat-exchanger network benchmark of Swartz (1989) with its specified
    # standard deviations; the noise variances are not identifiable from its
    # three reduced balances, so every method receives the benchmark values.
    E["E8"] = [{"gen": "hen", "S": 16, "noise": nz, "noisevar": "spec"} for nz in ("gauss", "contam")]
    E["E8"] += [{"gen": "hen", "S": 16, "noise": "gauss", "noisevar": "spec", "ge": g} for g in (5, 10)]
    E["E9"] = e9_specs()
    return E


E9_RANGES = (1, 2, 3)          # multipliers of the E8 operating-range spreads
E9_REPS2 = 10                  # replicates of the secondary E9 configurations


def _hen_spec(m=1, known="all", noise="gauss", **kw):
    s = {"gen": "hen", "S": 16, "noise": noise, "noisevar": "spec"}
    if m != 1:
        s["hrange"] = m
    if known != "all":
        s["known"] = known
    s.update(kw)
    return s


def e9_specs():
    """E9: the heat-exchanger network over a widening operating range.

    Main grid (cfg.R replicates): range factor m in {1, 2, 3} x balance knowledge
    {all 17 balances, mass balances only} x {Gaussian, contaminated} noise.  The
    m = 1, all-balances cells are the E8 runs themselves.  Secondary (E9_REPS2
    replicates): Student-t3 noise, history length, gross errors and m = 4."""
    S = [_hen_spec(m, kn, nz) for m in E9_RANGES for kn in ("all", "mass") for nz in ("gauss", "contam")]
    S += [_hen_spec(m, "all", "t3", reps=E9_REPS2) for m in (2, 3)]
    S += [_hen_spec(3, "all", "gauss", n_hist=n, reps=E9_REPS2) for n in (100, 250, 1000)]
    S += [_hen_spec(m, "all", "gauss", ge=g, reps=E9_REPS2) for m in (2, 3) for g in (5, 10)]
    S += [_hen_spec(4, kn, "gauss", reps=E9_REPS2) for kn in ("all", "mass")]
    return S


def n_reps(spec, cfg):
    """Replicates of one configuration (secondary E9 cells use fewer)."""
    return min(cfg.R, spec.get("reps", cfg.R))


def run_all(cfg: Config, only=None, verbose=True):
    os.makedirs(cfg.run_dir, exist_ok=True)
    E = experiment_specs(cfg)
    jobs = [(e, s, r) for e, specs in E.items() if (only is None or e in only)
            for s in specs for r in range(n_reps(s, cfg))]
    done = 0
    t_start = time.time()
    for e, spec, rep in jobs:
        path = os.path.join(cfg.run_dir, run_key(spec, cfg, rep) + ".json")
        if os.path.exists(path):
            done += 1
            continue
        t0 = time.time()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = one_run(spec, cfg, rep)
        except Exception as exc:          # one pathological replicate must not stop the study
            import traceback
            res = {"spec": spec, "rep": rep, "failed": True,
                   "error": f"{type(exc).__name__}: {exc}",
                   "trace": traceback.format_exc()[-2000:]}
            print(f"  !! run failed and is skipped: {res['error']}", flush=True)
        res["exp"] = e
        with open(path, "w") as f:
            json.dump(res, f)
        done += 1
        if verbose:
            el = time.time() - t_start
            print(f"[{done}/{len(jobs)}] {e} {spec} rep={rep}  {time.time() - t0:.1f}s "
                  f"(elapsed {el / 60:.1f} min)", flush=True)
    return load_runs(cfg)


def load_runs(cfg: Config):
    out = []
    if not os.path.isdir(cfg.run_dir):
        return out
    E = experiment_specs(cfg)
    wanted = {}
    for e, specs in E.items():
        for s in specs:
            for r in range(n_reps(s, cfg)):
                wanted.setdefault(run_key(s, cfg, r), []).append(e)
    for fn in os.listdir(cfg.run_dir):
        key = fn[:-5]
        if key in wanted:
            with open(os.path.join(cfg.run_dir, fn)) as f:
                res = json.load(f)
            if res.get("failed"):
                continue
            res["exps"] = wanted[key]
            out.append(res)
    return out


def failed_runs(cfg: Config):
    """List of (spec, rep, error) for runs that failed and were skipped."""
    out = []
    if os.path.isdir(cfg.run_dir):
        for fn in os.listdir(cfg.run_dir):
            with open(os.path.join(cfg.run_dir, fn)) as f:
                res = json.load(f)
            if res.get("failed"):
                out.append((res["spec"], res["rep"], res["error"]))
    return out


# ---------------------------------------------------------------------------
# Aggregation and LaTeX output
# ---------------------------------------------------------------------------


def _sel(runs, **kw):
    out = []
    for r in runs:
        s = r["spec"]
        if all(s.get(k, None if k != "ge" else 0) == v for k, v in kw.items()):
            out.append(r)
    return out


def _med(runs, key):
    v = np.array([r[key] for r in runs if key in r and r[key] is not None], float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    return float(np.median(v)), float(np.percentile(v, 25)), float(np.percentile(v, 75))


def fmt_p(p):
    """p-value for tables and text: three decimals, scientific below 0.001."""
    if p is None or not np.isfinite(p):
        return "--"
    if p < 1e-3:
        m, e = f"{p:.0e}".split("e")
        return f"${m}\\times10^{{{int(e)}}}$"
    return f"{p:.3f}"


def fmt(x, nd=3):
    if x is None or not np.isfinite(x):
        return "--"
    if abs(x) >= 100:
        return f"{x:.0f}"
    if abs(x) >= 10:
        return f"{x:.1f}"
    return f"{x:.{nd}f}"


class Macros:
    def __init__(self):
        self.d = {}

    def put(self, key, val, nd=3):
        self.d[key] = fmt(val, nd) if not isinstance(val, str) else val

    def write(self, path, keys_path=None):
        with open(path, "w") as f:
            f.write("% Auto-generated by tabpfn_dr.py -- do not edit.\n")
            for k in sorted(self.d):
                f.write(f"\\expandafter\\def\\csname res@{k}\\endcsname{{{self.d[k]}}}\n")
        with open(keys_path or os.path.join(os.path.dirname(path), "macro_keys.txt"), "w") as f:
            f.write("\n".join(f"\\res{{{k}}} = {self.d[k]}" for k in sorted(self.d)))


def _table(path, header, rows, colspec, caption_note=None):
    with open(path, "w") as f:
        f.write("% Auto-generated by tabpfn_dr.py -- do not edit.\n")
        f.write(f"\\begin{{tabular}}{{{colspec}}}\n\\toprule\n")
        for h in header:
            f.write(h + " \\\\\n")
        f.write("\\midrule\n")
        for r in rows:
            f.write(" & ".join(r) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")


def _cell(runs, key, iqr=False):
    m, lo, hi = _med(runs, key)
    if not iqr or not np.isfinite(m):
        return fmt(m)
    return f"{fmt(m)} {{\\scriptsize[{fmt(lo)}, {fmt(hi)}]}}"


def wilcoxon_holm(pairs):
    """pairs: list of (label, a_values, b_values) -> list of (label, med diff, p_holm)."""
    raw = []
    for lab, a, b in pairs:
        a, b = np.asarray(a), np.asarray(b)
        ok = np.isfinite(a) & np.isfinite(b)
        a, b = a[ok], b[ok]
        if len(a) < 2 or np.allclose(a, b):
            p = np.nan
        else:
            p = stats.wilcoxon(a, b, zero_method="wilcox").pvalue
        raw.append((lab, float(np.median(a - b)) if len(a) else np.nan, p))
    ps = np.array([r[2] for r in raw], float)
    order = np.argsort(np.where(np.isfinite(ps), ps, np.inf))
    m = int(np.isfinite(ps).sum())
    adj = np.full(len(ps), np.nan)
    running = 0.0
    for rank, idx in enumerate(order):
        if not np.isfinite(ps[idx]):
            continue
        running = max(running, min(1.0, (m - rank) * ps[idx]))
        adj[idx] = running
    return [(lab, md, adj[i]) for i, (lab, md, _) in enumerate(raw)]


NOISE_LABEL = {"gauss": "Gaussian", "hetero": "Heteroscedastic", "t3": "Student-$t_3$",
               "skew": "Skew-normal", "contam": "Contaminated"}


def _e9(runs, m=1, known="all", noise="gauss", ge=0, n_hist=None):
    """HEN runs of one E8/E9 cell (default history length unless n_hist is given)."""
    out = []
    for r in _sel(runs, gen="hen", noise=noise, ge=ge):
        s = r["spec"]
        if s.get("hrange", 1) == m and s.get("known", "all") == known and s.get("n_hist") == n_hist:
            out.append(r)
    return out


def _e2(runs, nz):
    return [r for r in _sel(runs, gen="flowsheet", S=16, noise=nz, ge=0)
            if "n_hist" not in r["spec"] and "fd_step" not in r["spec"]]


def write_outputs(cfg: Config, runs=None):
    runs = runs if runs is not None else load_runs(cfg)
    os.makedirs(cfg.out_dir, exist_ok=True)
    os.makedirs(cfg.fig_dir, exist_ok=True)
    M = Macros()
    M.put("meta/mode", cfg.mode)
    M.put("meta/codeversion", CODE_VERSION)
    M.put("meta/coderevision", CODE_REVISION)
    M.put("meta/backend", cfg.backend)
    M.put("meta/version", cfg.tabpfn_version)
    M.put("meta/R", str(cfg.R))
    M.put("meta/ntest", str(cfg.n_test))
    M.put("meta/nhist", str(cfg.n_hist))
    M.put("meta/nruns", str(len(runs)))
    M.put("meta/nfailed", str(len(failed_runs(cfg))))
    M.put("meta/invalid_frac", _med(runs, "diag/invalid_frac")[0], 4)
    M.put("meta/h", fmt(cfg.fd_step, 2))
    M.put("meta/knn", str(k_nearest(cfg.n_hist, 16)))
    try:
        import tabpfn
        M.put("meta/tabpfnver", getattr(tabpfn, "__version__", "n/a"))
    except Exception:
        M.put("meta/tabpfnver", "n/a")
    tests = []          # (configuration, comparison, metric, runs)

    # ---- E1: linear-Gaussian networks
    e1 = {S: _sel(runs, gen="gauss_state", S=S, noise="gauss") for S in (8, 16, 24)}
    rows = []
    for S, rr in e1.items():
        rows.append([str(S)] + [_cell(rr, f"{m}/ERR") for m in
                                ("Bayes-oracle", "WLS-oracle", "WLS-AM", "WLS-cov", "GLG-H", "TPFN-H")]
                    + [_cell(rr, "diag/kl")])
        for m in ("Bayes-oracle", "WLS-oracle", "WLS-AM", "WLS-cov", "GLG-H", "KNN-H", "TPFN-H",
                  "TPFN-H-inv", "TPFN-post", "TPFN-Linv", "IPCA", "GLG-MF", "TPFN-MF", "TPFN-MF-khat"):
            M.put(f"E1/S{S}/{m}/ERR", _med(rr, f"{m}/ERR")[0])
        for key in ("kl", "delta", "khat_acc", "noisevar_logerr", "noisevar_logerr_inv", "eps_lam", "cond"):
            M.put(f"E1/S{S}/{key}", _med(rr, f"diag/{key}")[0])
        M.put(f"E1/S{S}/pnr_med", _med(rr, "pnr_med")[0], 1)
        M.put(f"E1/S{S}/pnr_max", _med(rr, "pnr_max")[0], 1)
        M.put(f"E1/S{S}/kappa", _med(rr, "kappa")[0], 1)
        M.put(f"cost/E1/S{S}/extract_obs", _med(rr, "t_extract_obs")[0], 2)
    allE1 = [r for rr in e1.values() for r in rr]
    if allE1:
        M.put("E1/pnr_med", float(np.median([r["pnr_med"] for r in allE1])), 1)
        M.put("E1/pnr_max", float(np.max([r["pnr_max"] for r in allE1])), 1)
    tests += [("E1, $d=16$", "TPFN-H vs WLS-AM", "ERR", e1[16]),
              ("E1, $d=16$", "TPFN-H vs GLG-H", "ERR", e1[16])]
    _table(os.path.join(cfg.out_dir, "tab_e1.tex"),
           ["$d$ & Bayes oracle & WLS-oracle & WLS-AM & WLS-cov & GLG-H & TPFN-H & KL"],
           rows, "rccccccc")

    # ---- E2: five error models
    hyb = ["WLS-oracle", "WLS-AM", "Robust-TB", "GLG-H", "TPFN-H", "TPFN-HR"]
    rows = []
    for nz in ("gauss", "hetero", "t3", "skew", "contam"):
        rr = _e2(runs, nz)
        rows.append([NOISE_LABEL[nz]] + [_cell(rr, f"{m}/ERR") for m in hyb])
        for m in hyb + ["KNN-H", "Robust-TB-mis", "TPFN-HR-mis", "TPFN-post", "TPFN-proj", "TPFN-H-inv",
                        "TPFN-glob", "TPFN-Linv", "IPCA", "GLG-MF", "KNN-MF", "TPFN-MF", "TPFN-MF-khat"]:
            M.put(f"E2/{nz}/{m}/ERR", _med(rr, f"{m}/ERR")[0])
    tests += [("E2, Gaussian", "TPFN-H vs WLS-AM", "ERR", _e2(runs, "gauss")),
              ("E2, Heteroscedastic", "TPFN-H vs WLS-AM", "ERR", _e2(runs, "hetero")),
              ("E2, Heteroscedastic", "TPFN-H vs GLG-H", "ERR", _e2(runs, "hetero")),
              ("E2, Heteroscedastic", "TPFN-H vs KNN-H", "ERR", _e2(runs, "hetero")),
              ("E2, Student-$t_3$", "TPFN-HR vs Robust-TB", "ERR", _e2(runs, "t3")),
              ("E2, Skew-normal", "TPFN-H vs GLG-H", "ERR", _e2(runs, "skew")),
              ("E2, Contaminated", "TPFN-HR vs Robust-TB", "ERR", _e2(runs, "contam"))]
    _table(os.path.join(cfg.out_dir, "tab_e2.tex"),
           ["Noise & WLS-oracle & WLS-AM & Robust-TB & GLG-H & TPFN-H & TPFN-HR"],
           rows, "lcccccc")

    # ---- robustness of the robust estimators to their tuning
    rows = []
    for nz in ("t3", "contam"):
        rr = _e2(runs, nz)
        rows.append([NOISE_LABEL[nz]] + [_cell(rr, f"{m}/ERR") for m in
                                         ("Robust-TB", "Robust-TB-mis", "TPFN-HR", "TPFN-HR-mis")])
    _table(os.path.join(cfg.out_dir, "tab_robust.tex"),
           ["Noise & \\multicolumn{2}{c}{Robust-TB} & \\multicolumn{2}{c}{TPFN-HR}",
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5} & $(0.1,10)$ & $(0.05,5)$ & $(0.1,10)$ & $(0.05,5)$"],
           rows, "lcccc")

    # ---- identification of the noise variances: forward versus inverse route
    rows = []
    icases = [(f"E1 linear-Gaussian, $d={S}$", e1[S], f"E1S{S}") for S in (8, 16, 24)]
    icases += [(f"E2 {NOISE_LABEL[nz]}", _e2(runs, nz), nz) for nz in ("gauss", "hetero", "t3", "skew", "contam")]
    for lab, rr, tag in icases:
        vals = [("pnr", "pnr_med", 1), ("kappa", "kappa", 1), ("epslam", "diag/eps_lam", 3),
                ("epsf", "diag/noisevar_logerr", 3), ("ERRf", "TPFN-H/ERR", 3)]
        row = [lab]
        for short, key, nd in vals:
            m_ = _med(rr, key)[0]
            row.append(fmt(m_, nd))
            M.put(f"ident/{tag}/{short}", m_, nd)
        rows.append(row)
    _table(os.path.join(cfg.out_dir, "tab_ident.tex"),
           ["Case & PNR$^\\ast$ & $\\kappa^\\ast$ & $\\epsilon_{\\Lambda}^\\ast$ & "
            "$\\epsilon_{\\sigma^2}^\\ast$ & ERR of TPFN-H"],
           rows, "lccccc")

    # ---- E3: gross errors
    geds = ("MT-oracle", "MT-AM", "Tail-GLG", "Tail-TPFN")
    e3 = {g: _sel(runs, gen="flowsheet", S=16, noise="gauss", ge=g) for g in (3, 5, 10)}
    allE3 = [r for rr in e3.values() for r in rr]
    rows = []
    for m in geds:
        row = [m, _cell(allE3, f"{m}/FA")]
        M.put(f"E3/{m}/FA", _med(allE3, f"{m}/FA")[0])
        for g, rr in e3.items():
            row += [_cell(rr, f"{m}/POWER"), _cell(rr, f"{m}/LOC")]
            M.put(f"E3/ge{g}/{m}/POWER", _med(rr, f"{m}/POWER")[0])
            M.put(f"E3/ge{g}/{m}/LOC", _med(rr, f"{m}/LOC")[0])
        rows.append(row)
    _table(os.path.join(cfg.out_dir, "tab_e3.tex"),
           ["Test & False alarm & \\multicolumn{2}{c}{$\\delta=3\\sigma$} & "
            "\\multicolumn{2}{c}{$\\delta=5\\sigma$} & \\multicolumn{2}{c}{$\\delta=10\\sigma$}",
            "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8} & & Power & Loc. & Power & Loc. & Power & Loc."],
           rows, "lccccccc")
    rows = []
    for m in ("WLS-oracle", "WLS-AM", "Robust-TB", "GLG-H", "TPFN-H", "TPFN-HR"):
        rows.append([m] + [_cell(rr, f"{m}/ERRge") for rr in e3.values()])
        for g, rr in e3.items():
            M.put(f"E3/ge{g}/{m}/ERRge", _med(rr, f"{m}/ERRge")[0])
    tests += [("E3, $\\delta=5\\sigma$", "TPFN-HR vs Robust-TB", "ERRge", e3[5])]
    _table(os.path.join(cfg.out_dir, "tab_e3_err.tex"),
           ["Estimator & $\\delta=3\\sigma$ & $\\delta=5\\sigma$ & $\\delta=10\\sigma$"], rows, "lccc")
    _fig_e3(cfg, runs, geds)

    # ---- E4: bilinear mixer-splitter
    e4 = {nz: _sel(runs, gen="mixsplit", noise=nz) for nz in ("gauss", "hetero")}
    rows = []
    for m in ("WLS-oracle", "WLS-AM", "Robust-TB", "GLG-H", "TPFN-H", "TPFN-HR",
              "IPCA", "GLG-MF", "KNN-MF", "TPFN-MF"):
        row = ["WLS (nominal)" if m == "WLS-AM" else m]
        for nz, rr in e4.items():
            row += [_cell(rr, f"{m}/ERR"), _cell(rr, f"{m}/VIOL")]
            M.put(f"E4/{nz}/{m}/ERR", _med(rr, f"{m}/ERR")[0])
            M.put(f"E4/{nz}/{m}/VIOL", _med(rr, f"{m}/VIOL")[0])
        rows.append(row)
    for nz, lab in (("gauss", "Gaussian"), ("hetero", "Heteroscedastic")):
        tests += [(f"E4, {lab}", "TPFN-MF vs IPCA", "ERR", e4[nz]),
                  (f"E4, {lab}", "TPFN-MF vs GLG-MF", "ERR", e4[nz])]
    tests += [("E4, Gaussian", "TPFN-H vs GLG-H", "ERR", e4["gauss"])]
    _table(os.path.join(cfg.out_dir, "tab_e4.tex"),
           ["Estimator & \\multicolumn{2}{c}{Gaussian} & \\multicolumn{2}{c}{Heteroscedastic}",
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5} & ERR & Viol. & ERR & Viol."],
           rows, "lcccc")

    # ---- backend ablation: what TabPFN adds over linear-Gaussian conditionals
    cases = [("E1 linear-Gaussian, $d=16$", e1[16], "E1")]
    cases += [(f"E2 {NOISE_LABEL[nz]}", _e2(runs, nz), f"E2{nz}") for nz in ("gauss", "hetero", "t3", "skew", "contam")]
    cases += [("E4 bilinear, Gaussian", e4["gauss"], "E4gauss"), ("E4 bilinear, heterosc.", e4["hetero"], "E4hetero")]
    cols = ("GLG-H", "KNN-H", "TPFN-H", "IPCA", "GLG-MF", "KNN-MF", "TPFN-MF")
    rows = []
    for lab, rr, tag in cases:
        rows.append([lab] + [_cell(rr, f"{m}/ERR") for m in cols])
        for m in cols:
            M.put(f"B/{tag}/{m}/ERR", _med(rr, f"{m}/ERR")[0])
    _table(os.path.join(cfg.out_dir, "tab_backend.tex"),
           ["Configuration & \\multicolumn{3}{c}{Balances known} & \\multicolumn{4}{c}{Balances learned}",
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-8} & GLG-H & KNN-H & TPFN-H & IPCA & GLG-MF & KNN-MF & TPFN-MF"],
           rows, "lccccccc")

    # ---- E5: model-free regime
    cases = [("Linear-Gaussian, $d=16$", e1[16], "lin"), ("Flowsheet, Gaussian", _e2(runs, "gauss"), "fsg"),
             ("Flowsheet, heterosc.", _e2(runs, "hetero"), "fsh"),
             ("Bilinear, Gaussian", e4["gauss"], "msg"), ("Bilinear, heterosc.", e4["hetero"], "msh")]
    rows = []
    keys = ("IPCA/ERR", "IPCA/ANGLE", "IPCA/VIOL", "GLG-MF/ERR", "GLG-MF/ANGLE", "TPFN-MF/ERR",
            "TPFN-MF/ANGLE", "TPFN-MF/VIOL", "TPFN-MF-khat/ERR", "diag/khat_acc")
    for lab, rr, tag in cases:
        rows.append([lab] + [_cell(rr, k) for k in keys])
        for k in keys:
            M.put(f"E5/{tag}/{k}", _med(rr, k)[0])
    _table(os.path.join(cfg.out_dir, "tab_e5.tex"),
           ["Case & \\multicolumn{3}{c}{IPCA} & \\multicolumn{2}{c}{GLG-MF} & \\multicolumn{3}{c}{TPFN-MF ($k$ given)} & "
            "\\multicolumn{2}{c}{TPFN-MF ($\\hat k$)}",
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-9}\\cmidrule(lr){10-11} & ERR & Angle & Viol. & "
            "ERR & Angle & ERR & Angle & Viol. & ERR & $\\hat k=k$"],
           rows, "lcccccccccc")

    # ---- E6: amount of history
    _fig_e6(cfg, runs, M)

    # ---- E7: component ablations on the heteroscedastic flowsheet
    base = _e2(runs, "hetero")
    variants = [("TPFN-H", f"Full hybrid method (TPFN-H, $h={fmt(cfg.fd_step, 2)}$)", "base"),
                ("TPFN-post", "Posterior mean only, no projection", "post"),
                ("TPFN-proj", "Projection only, no learned prior", "proj"),
                ("TPFN-glob", "Global instead of local noise variances", "glob"),
                ("TPFN-H-inv", "Noise variances by the inverse route (Almasy--Mah form)", "inv"),
                ("TPFN-Linv", "Plug-in of $\\hat\\Lambda^{-1}$ as covariance (Lemma~1)", "linv"),
                ("TPFN-H-mom", "Moment-matched instead of quantile-matched conditionals", "mom")]
    rows = []
    for m, lab, tag in variants:
        rows.append([lab, _cell(base, f"{m}/ERR", iqr=True), _cell(base, f"{m}/VIOL")])
        M.put(f"E7/{tag}/ERR", _med(base, f"{m}/ERR")[0])
        M.put(f"E7/{tag}/VIOL", _med(base, f"{m}/VIOL")[0])
    for h in E7_STEPS:
        rr = _sel(runs, gen="flowsheet", S=16, noise="hetero", fd_step=h)
        rows.append([f"Finite-difference step $h={h}$", _cell(rr, "TPFN-H/ERR", iqr=True),
                     _cell(rr, "TPFN-H/VIOL")])
        M.put(f"E7/h{h}/ERR", _med(rr, "TPFN-H/ERR")[0])
    tests += [("E7, heterosc.", f"TPFN-H vs {m}", "ERR", base)
              for m in ("TPFN-H-mom", "TPFN-post", "TPFN-proj", "TPFN-glob", "TPFN-H-inv")]
    _table(os.path.join(cfg.out_dir, "tab_e7.tex"), ["Variant & ERR & Viol."], rows, "lcc")

    # ---- E8: heat-exchanger network benchmark (Swartz, 1989)
    e8 = {nz: _e9(runs, 1, "all", nz) for nz in ("gauss", "contam")}
    e8ge = {g: _e9(runs, 1, "all", "gauss", ge=g) for g in (5, 10)}
    est8 = [("WLS-AM", "WLS (benchmark $\\sigma$)"), ("Robust-TB", "Robust-TB"), ("GLG-H", "GLG-H"),
            ("KNN-H", "KNN-H"), ("TPFN-H", "TPFN-H"), ("TPFN-HR", "TPFN-HR"),
            ("IPCA", "IPCA"), ("GLG-MF", "GLG-MF"), ("TPFN-MF", "TPFN-MF"), ("TPFN-MF-khat", "TPFN-MF ($\\hat k$)")]
    rows = []
    for m, lab in est8:
        row = [lab]
        for nz in ("gauss", "contam"):
            for key in ("ERR", "ERR_red", "ERR_nonred"):
                row.append(_cell(e8[nz], f"{m}/{key}"))
                M.put(f"hen/{nz}/{m}/{key}", _med(e8[nz], f"{m}/{key}")[0])
            M.put(f"hen/{nz}/{m}/VIOL", _med(e8[nz], f"{m}/VIOL")[0])
        row.insert(4, _cell(e8["gauss"], f"{m}/VIOL"))
        rows.append(row)
        for g, rr in e8ge.items():
            M.put(f"hen/ge{g}/{m}/ERRge", _med(rr, f"{m}/ERRge")[0])
    _table(os.path.join(cfg.out_dir, "tab_hen.tex"),
           ["Estimator & \\multicolumn{4}{c}{Gaussian noise} & \\multicolumn{3}{c}{Contaminated noise}",
            "\\cmidrule(lr){2-5}\\cmidrule(lr){6-8} & ERR & redundant & non-red. & Viol. & ERR & redundant & non-red."],
           rows, "lccccccc")
    for key in ("pnr_med", "kappa"):
        M.put(f"hen/{key}", _med(e8["gauss"], key)[0], 1)
    for key in ("khat_acc", "khat_med", "pit_ks", "cov90", "delta"):
        M.put(f"hen/diag/{key}", _med(e8["gauss"], f"diag/{key}")[0])
    for m in ("TPFN-MF", "IPCA", "GLG-MF"):
        M.put(f"hen/gauss/{m}/ANGLE", _med(e8["gauss"], f"{m}/ANGLE")[0], 1)
    ged8 = ("MT-oracle", "Tail-GLG", "Tail-TPFN")
    allge = [r for rr in e8ge.values() for r in rr]
    rows = []
    for m in ged8:
        row = ["MT" if m == "MT-oracle" else m, _cell(allge, f"{m}/FA")]
        M.put(f"hen/{m}/FA", _med(allge, f"{m}/FA")[0])
        for g, rr in e8ge.items():
            for tag in ("red", "nonred"):
                row += [_cell(rr, f"{m}/POWER_{tag}"), _cell(rr, f"{m}/LOC_{tag}")]
                M.put(f"hen/ge{g}/{m}/POWER_{tag}", _med(rr, f"{m}/POWER_{tag}")[0])
                M.put(f"hen/ge{g}/{m}/LOC_{tag}", _med(rr, f"{m}/LOC_{tag}")[0])
        rows.append(row)
    _table(os.path.join(cfg.out_dir, "tab_hen_ge.tex"),
           ["Test & False & \\multicolumn{4}{c}{$\\delta=5\\sigma$} & \\multicolumn{4}{c}{$\\delta=10\\sigma$}",
            "\\cmidrule(lr){3-6}\\cmidrule(lr){7-10} & alarm & \\multicolumn{2}{c}{redundant} & "
            "\\multicolumn{2}{c}{non-redundant} & \\multicolumn{2}{c}{redundant} & \\multicolumn{2}{c}{non-redundant}",
            "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10} & & Power & Loc. & "
            "Power & Loc. & Power & Loc. & Power & Loc."],
           rows, "lccccccccc")
    tests += [("E8, Gaussian", "TPFN-H vs WLS-AM", "ERR", e8["gauss"]),
              ("E8, Gaussian", "TPFN-H vs GLG-H", "ERR", e8["gauss"]),
              ("E8, Contaminated", "TPFN-HR vs Robust-TB", "ERR", e8["contam"]),
              ("E8, Gaussian", "TPFN-MF vs IPCA", "ERR", e8["gauss"])]

    # ---- validation layers 1-3
    rows = []
    dcases = [("E1 linear-Gaussian, $d=16$", e1[16], "E1")]
    dcases += [(f"E2 {NOISE_LABEL[nz]}", _e2(runs, nz), nz) for nz in ("gauss", "hetero", "t3", "skew", "contam")]
    dcases += [("E4 bilinear, Gaussian", e4["gauss"], "E4"),
               ("E8 heat-exchanger network", e8["gauss"], "E8")]
    dkeys = ("kl", "abs_bowley", "moors", "tail", "w1", "r2", "pit_ks", "cov90", "delta", "pdproj",
             "noisevar_logerr", "khat_acc")
    for lab, rr, tag in dcases:
        row = [lab]
        for k in dkeys:
            row.append("n/a" if (tag in ("E4", "E8") and k == "noisevar_logerr") else _cell(rr, f"diag/{k}"))
            M.put(f"diag/{tag}/{k}", _med(rr, f"diag/{k}")[0])
        rows.append(row)
    _table(os.path.join(cfg.out_dir, "tab_diag.tex"),
           ["Case & KL$^\\ast$ & $|b_{\\mathrm{B}}|$ & $\\kappa_{\\mathrm{M}}$ & $P_{4s}$ & $W_1/s$ & "
            "$R^2_{\\mathrm{quad}}$ & PIT KS & Cov.\\ 90\\% & $\\bar\\delta$ & PD proj. & "
            "$\\epsilon_{\\sigma^2}^\\ast$ & $\\hat k=k$"],
           rows, "lcccccccccccc")

    # ---- extraction ablation
    e2h = _e2(runs, "hetero")
    rows = []
    for lab, sfx, m in (("Quantile-matched (proposed)", "", "TPFN-H"),
                        ("Moment-matched", "_mom", "TPFN-H-mom")):
        rows.append([lab, _cell(e1[16], f"diag/kl{sfx}"), _cell(e1[16], f"diag/delta{sfx}"),
                     _cell(e1[16], f"diag/noisevar_logerr{sfx}"), _cell(e1[16], f"{m}/ERR"),
                     _cell(e2h, f"diag/delta{sfx}"), _cell(e2h, f"diag/noisevar_logerr{sfx}"),
                     _cell(e2h, f"{m}/ERR")])
        tag = "q" if sfx == "" else "m"
        M.put(f"X/{tag}/E1/kl", _med(e1[16], f"diag/kl{sfx}")[0])
        M.put(f"X/{tag}/E1/delta", _med(e1[16], f"diag/delta{sfx}")[0])
        M.put(f"X/{tag}/E1/eps", _med(e1[16], f"diag/noisevar_logerr{sfx}")[0])
        M.put(f"X/{tag}/E1/ERR", _med(e1[16], f"{m}/ERR")[0])
        M.put(f"X/{tag}/E2h/delta", _med(e2h, f"diag/delta{sfx}")[0])
        M.put(f"X/{tag}/E2h/eps", _med(e2h, f"diag/noisevar_logerr{sfx}")[0])
        M.put(f"X/{tag}/E2h/ERR", _med(e2h, f"{m}/ERR")[0])
    M.put("X/varratio", _med(runs, "diag/var_ratio_mom")[0])
    M.put("X/kurtmom", _med(runs, "diag/kurt_mom")[0])
    _table(os.path.join(cfg.out_dir, "tab_extract.tex"),
           ["Local summary & \\multicolumn{4}{c}{E1 linear-Gaussian, $d=16$} & "
            "\\multicolumn{3}{c}{E2 heteroscedastic flowsheet}",
            "\\cmidrule(lr){2-5}\\cmidrule(lr){6-8} & KL & $\\bar\\delta$ & $\\epsilon_{\\sigma^2}$ & ERR "
            "& $\\bar\\delta$ & $\\epsilon_{\\sigma^2}$ & ERR"],
           rows, "lccccccc")

    # ---- computational cost (seconds)
    rows = []
    for S, rr in e1.items():
        rows.append([str(S), _cell(rr, "t_extract_obs"), _cell(rr, "t_gauss_obs"), _cell(rr, "t_est_obs"),
                     _cell(rr, "t_ipca")])
    _table(os.path.join(cfg.out_dir, "tab_cost.tex"),
           ["$d$ & TabPFN extraction / obs. & Gaussian extraction / obs. & Estimator / obs. & IPCA fit (once)"],
           rows, "rcccc")
    M.put("cost/extract_obs", _med(runs, "t_extract_obs")[0], 2)
    M.put("cost/est_obs", _med(runs, "t_est_obs")[0], 4)
    M.put("cost/ipca", _med(runs, "t_ipca")[0], 2)

    # ---- E9: widening operating range of the heat-exchanger network
    try:
        _outputs_e9(cfg, runs, M)
    except Exception as exc:              # E9 is optional: never block the other outputs
        print(f"  !! E9 outputs skipped: {type(exc).__name__}: {exc}")

    # ---- paired tests
    pairs = []
    for conf, comp, metric, rr in tests:
        a_, b_ = comp.split(" vs ")
        xa = [r.get(f"{a_}/{metric}", np.nan) for r in rr]
        xb = [r.get(f"{b_}/{metric}", np.nan) for r in rr]
        pairs.append((f"{conf}: {comp}" + (" (ERR$_{\\mathrm{ge}}$)" if metric == "ERRge" else ""), xa, xb))
    res = wilcoxon_holm(pairs)
    M.put("meta/ntests", str(len(res)))
    rows = []
    for (lab, md, p) in res:
        e, c = lab.split(": ", 1)
        rows.append([e, c, fmt(md), fmt_p(p)])
        key = "".join(ch for ch in e + "/" + c.replace(" vs ", "-vs-") if ch.isalnum() or ch in "=-/")
        M.put(f"test/{key}/p", fmt_p(p).strip("$"))
        M.put(f"test/{key}/diff", md)
    _table(os.path.join(cfg.out_dir, "tab_tests.tex"),
           ["Configuration & Comparison & Median $\\Delta$ & $p_{\\mathrm{Holm}}$"], rows, "llcc")

    M.write(os.path.join(cfg.out_dir, "macros.tex"))
    return M


E9_HYB = (("WLS-AM", "WLS-AM"), ("GLG-H", "GLG-H"), ("KNN-H", "KNN-H"), ("TPFN-H", "TPFN-H"))
E9_MF = (("IPCA", "IPCA"), ("GLG-MF", "GLG-MF"), ("KNN-MF", "KNN-MF"), ("TPFN-MF", "TPFN-MF"))


def _outputs_e9(cfg, runs, M):
    if not any(r["spec"].get("gen") == "hen" and "hrange" in r["spec"] for r in runs):
        print("  (no E9 runs yet)")
        return
    ms = [m for m in E9_RANGES + (4,) if _e9(runs, m, "all", "gauss")]
    # nonlinearity index of the operating manifold, true and estimated from a noisy history
    for m in ms:
        ni, ni_hat = HeatExchangerNetwork(m).nonlinearity_index(n=2000, seed=11, n_hist=cfg.n_hist)
        M.put(f"e9/m{m}/NI", ni, 2)
        M.put(f"e9/m{m}/NIhat", ni_hat, 2)
    main = [m for m in E9_RANGES if m in ms]
    # Gaussian noise: hybrid estimators with all / mass-only balances, model-free estimators
    for nz, fname in (("gauss", "tab_e9_range.tex"), ("contam", "tab_e9_contam.tex")):
        hyb = E9_HYB if nz == "gauss" else E9_HYB[:2] + (("Robust-TB", "Robust-TB"), ("TPFN-H", "TPFN-H"),
                                                          ("TPFN-HR", "TPFN-HR"))
        rows = [["$\\mathrm{NI}$ (true / from history)"]
                + [f"{M.d.get(f'e9/m{m}/NI', '--')} / {M.d.get(f'e9/m{m}/NIhat', '--')}" for m in main] * 2]
        for meth, lab in hyb:
            row = [lab]
            for kn in ("all", "mass"):
                for m in main:
                    rr = _e9(runs, m, kn, nz)
                    row.append(_cell(rr, f"{meth}/ERR"))
                    for key in ("ERR", "ERR_red", "ERR_nonred", "VIOL", "VIOLfull"):
                        M.put(f"e9/{nz}/{kn}/m{m}/{meth}/{key}", _med(rr, f"{meth}/{key}")[0])
            rows.append(row)
        for meth, lab in E9_MF:
            row = [lab]
            for m in main:
                rr = _e9(runs, m, "all", nz)
                row.append(_cell(rr, f"{meth}/ERR"))
                for key in ("ERR", "ERR_red", "ERR_nonred"):
                    M.put(f"e9/{nz}/mf/m{m}/{meth}/{key}", _med(rr, f"{meth}/{key}")[0])
            row += [""] * len(main)          # model-free estimators use no balances
            rows.append(row)
        nm = len(main)
        _table(os.path.join(cfg.out_dir, fname),
               [f"Estimator & \\multicolumn{{{nm}}}{{c}}{{All 17 balances known}} & "
                f"\\multicolumn{{{nm}}}{{c}}{{Mass balances only}}",
                f"\\cmidrule(lr){{2-{1 + nm}}}\\cmidrule(lr){{{2 + nm}-{1 + 2 * nm}}} & "
                + " & ".join([f"$m={m}$" for m in main] * 2)],
               rows, "l" + "c" * (2 * nm))
    for m in main:
        rr = _e9(runs, m, "all", "gauss")
        M.put(f"e9/m{m}/khat_med", _med(rr, "diag/khat_med")[0], 1)
        for meth in ("TPFN-MF", "IPCA", "GLG-MF"):
            M.put(f"e9/m{m}/{meth}/ANGLE", _med(rr, f"{meth}/ANGLE")[0], 1)
    # secondary configurations
    sec = []
    for m in (2, 3):
        sec.append((f"Student-$t_3$, $m={m}$", _e9(runs, m, "all", "t3"), f"t3/m{m}"))
    for n in (100, 250, 1000):
        sec.append((f"$n={n}$, $m=3$", _e9(runs, 3, "all", "gauss", n_hist=n), f"n{n}/m3"))
    sec.append((f"$n={cfg.n_hist}$, $m=3$", _e9(runs, 3, "all", "gauss"), f"n{cfg.n_hist}/m3"))
    for kn in ("all", "mass"):
        sec.append((f"$m=4$, {'all' if kn == 'all' else 'mass-only'} balances", _e9(runs, 4, kn, "gauss"), f"m4/{kn}"))
    meths = ("WLS-AM", "GLG-H", "TPFN-H", "IPCA", "KNN-MF", "TPFN-MF")
    rows = []
    for lab, rr, tag in sec:
        if not rr:
            continue
        rows.append([lab, str(len(rr))] + [_cell(rr, f"{x}/ERR") for x in meths])
        for x in meths:
            M.put(f"e9/{tag}/{x}/ERR", _med(rr, f"{x}/ERR")[0])
    _table(os.path.join(cfg.out_dir, "tab_e9_more.tex"),
           ["Configuration & $R$ & " + " & ".join(meths)], rows, "lc" + "c" * len(meths))
    # gross errors over the range (redundant sensors)
    rows = []
    for m in (1, 2, 3):
        for g in (5, 10):
            rr = _e9(runs, m, "all", "gauss", ge=g)
            if not rr:
                continue
            row = [f"$m={m}$, $\\delta={g}\\sigma$"]
            for t in ("MT-oracle", "Tail-GLG", "Tail-TPFN"):
                row += [_cell(rr, f"{t}/FA"), _cell(rr, f"{t}/POWER_red"), _cell(rr, f"{t}/LOC_red")]
                for key in ("FA", "POWER_red", "LOC_red", "POWER_nonred"):
                    M.put(f"e9/ge{g}/m{m}/{t}/{key}", _med(rr, f"{t}/{key}")[0])
            rows.append(row)
    _table(os.path.join(cfg.out_dir, "tab_e9_ge.tex"),
           ["Configuration & \\multicolumn{3}{c}{MT} & \\multicolumn{3}{c}{Tail-GLG} & \\multicolumn{3}{c}{Tail-TPFN}",
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10} & FA & Power & Loc. & FA & Power & Loc. "
            "& FA & Power & Loc."], rows, "l" + "c" * 9)
    # paired tests, a separate Holm family (the E1-E8 family is unchanged)
    pairs = []
    for m in (2, 3):
        rg, rm, rc = _e9(runs, m, "all", "gauss"), _e9(runs, m, "mass", "gauss"), _e9(runs, m, "all", "contam")
        for a_, b_, rr, tag in (("TPFN-MF", "IPCA", rg, "gauss"), ("TPFN-MF", "KNN-MF", rg, "gauss"),
                                ("TPFN-MF", "GLG-MF", rg, "gauss"), ("TPFN-H", "GLG-H", rg, "gauss, all"),
                                ("TPFN-H", "GLG-H", rm, "gauss, mass"), ("TPFN-H", "WLS-AM", rm, "gauss, mass"),
                                ("TPFN-HR", "Robust-TB", rc, "contam, all")):
            if rr:
                pairs.append((f"E9 m={m} ({tag}): {a_} vs {b_}",
                              [r.get(f"{a_}/ERR", np.nan) for r in rr], [r.get(f"{b_}/ERR", np.nan) for r in rr]))
    rows = []
    for (lab, md, pv) in wilcoxon_holm(pairs):
        e, c = lab.split(": ", 1)
        rows.append([e, c, fmt(md), fmt_p(pv)])
        key = "".join(ch for ch in e + "/" + c.replace(" vs ", "-vs-") if ch.isalnum() or ch in "=-/")
        M.put(f"test9/{key}/p", fmt_p(pv).strip("$"))
        M.put(f"test9/{key}/diff", md)
    _table(os.path.join(cfg.out_dir, "tab_tests_e9.tex"),
           ["Configuration & Comparison & Median $\\Delta$ & $p_{\\mathrm{Holm}}$"], rows, "llcc")
    _fig_e9(cfg, runs, main, M)



# ---------------------------------------------------------------------------
# Other tabular foundation models (Kumo Tabular, TabICLv2) on the E9 grid
# ---------------------------------------------------------------------------

MODEL_NAMES = ("kumo-small", "tabiclv2", "kumo-large")
MODEL_LABEL = {"tabpfn": "TabPFN v2", "kumo-small": "Kumo-S", "kumo-large": "Kumo-L",
               "tabiclv2": "TabICLv2", "GLG": "GLG"}


def model_cfg(cfg: Config, name: str) -> Config:
    """Configuration of the same study with another conditional model."""
    if name == "tabpfn":
        return cfg
    c = Config(**{**asdict(cfg), "backend": "sdm"})
    c.tabpfn_version = name
    return c


def model_study_specs(name: str):
    """E9 main grid (R replicates) and the 10-sigma gross errors at m = 1 (R)
    and m = 3 (E9_REPS2) for Kumo-S and TabICLv2; m = 3 Gaussian only for Kumo-L."""
    if name == "kumo-large":
        return [_hen_spec(3, kn, "gauss") for kn in ("all", "mass")]
    S = [_hen_spec(m, kn, nz) for m in E9_RANGES for kn in ("all", "mass") for nz in ("gauss", "contam")]
    S += [_hen_spec(1, "all", "gauss", ge=10), _hen_spec(3, "all", "gauss", ge=10, reps=E9_REPS2)]
    return S


def run_model_study(cfg: Config, names=MODEL_NAMES, verbose=True):
    """Runs the model study; replicates already in cfg.run_dir are skipped."""
    os.makedirs(cfg.run_dir, exist_ok=True)
    for name in names:
        mc = model_cfg(cfg, name)
        for r in range(cfg.R):
            for spec in model_study_specs(name):
                if r >= n_reps(spec, cfg):
                    continue
                path = os.path.join(cfg.run_dir, run_key(spec, mc, r) + ".json")
                if os.path.exists(path):
                    continue
                t0 = time.time()
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        res = one_run(spec, mc, r)
                except Exception as exc:
                    res = {"spec": spec, "rep": r, "failed": True, "error": f"{type(exc).__name__}: {exc}"}
                res["exp"] = "E9m"
                with open(path, "w") as f:
                    json.dump(res, f)
                if verbose:
                    print(f"{name} {spec} rep={r} {time.time() - t0:.0f}s", flush=True)


def _load_model_runs(cfg, name):
    mc = model_cfg(cfg, name)
    out = {}
    specs = model_study_specs("kumo-small" if name == "tabpfn" else name)
    for spec in specs:
        for r in range(n_reps(spec, cfg)):
            p = os.path.join(cfg.run_dir, run_key(spec, mc, r) + ".json")
            if os.path.exists(p):
                with open(p) as f:
                    res = json.load(f)
                if not res.get("failed"):
                    out[(json.dumps({k: v for k, v in spec.items() if k != "reps"}, sort_keys=True), r)] = res
    return out


def write_model_outputs(cfg: Config, names=MODEL_NAMES):
    """Table tab_models, paired tests tab_tests_models, figure fig_models and the
    macros models/... (appended to macros_models.tex)."""
    M = Macros()
    R = {"tabpfn": _load_model_runs(cfg, "tabpfn")}
    for nm in names:
        R[nm] = _load_model_runs(cfg, nm)
    M.put("models/nruns", str(sum(len(v) for k, v in R.items() if k != "tabpfn")))

    def sk(m, kn="all", nz="gauss", **kw):
        return json.dumps({k: v for k, v in _hen_spec(m, kn, nz, **kw).items() if k != "reps"}, sort_keys=True)

    def vals(name, spec_key, key):
        return {r: v[key] for (s, r), v in R[name].items() if s == spec_key and key in v}

    def med(d):
        return float(np.median(list(d.values()))) if d else np.nan

    # main table: ERR (Gaussian noise) per regime, conditional model and range factor
    regimes = (("all", "TPFN-H", "GLG-H", "WLS-AM", "All balances"),
               ("mass", "TPFN-H", "GLG-H", "WLS-AM", "Mass balances only"),
               ("mf", "TPFN-MF", "GLG-MF", "IPCA", "No balances ($k=3$)"))
    cols = ["tabpfn"] + [n for n in names if n != "kumo-large"] + (["kumo-large"] if "kumo-large" in names else [])
    rows = []
    pairs = []
    for reg, meth, glg, classic, title in regimes:
        rows.append([f"\\multicolumn{{{3 + len(cols)}}}{{l}}{{\\emph{{{title}}}}}"])
        for m in E9_RANGES:
            s = sk(m, "mass" if reg == "mass" else "all")
            row = [f"$m={m}$", fmt(med(vals("tabpfn", s, f"{classic}/ERR"))), fmt(med(vals("tabpfn", s, f"{glg}/ERR")))]
            M.put(f"models/{reg}/m{m}/classic/ERR", med(vals("tabpfn", s, f"{classic}/ERR")))
            M.put(f"models/{reg}/m{m}/GLG/ERR", med(vals("tabpfn", s, f"{glg}/ERR")))
            for nm in cols:
                v = med(vals(nm, s, f"{meth}/ERR"))
                row.append(fmt(v) if np.isfinite(v) else "--")
                if np.isfinite(v):
                    M.put(f"models/{reg}/m{m}/{nm}/ERR", v)
                if nm != "tabpfn" and np.isfinite(v):
                    a, b = vals("tabpfn", s, f"{meth}/ERR"), vals(nm, s, f"{meth}/ERR")
                    common = sorted(set(a) & set(b))
                    pairs.append((f"m={m} {reg}: {MODEL_LABEL[nm]} vs TabPFN", [b[r] for r in common], [a[r] for r in common],
                                  f"models/test/{reg}/m{m}/{nm}"))
            rows.append(row)
    # contaminated noise: robust hybrid
    rows.append([f"\\multicolumn{{{3 + len(cols)}}}{{l}}{{\\emph{{Contaminated noise, all balances (TPFN-HR; classical: Robust-TB)}}}}"])
    for m in E9_RANGES:
        s = sk(m, "all", "contam")
        row = [f"$m={m}$", fmt(med(vals("tabpfn", s, "Robust-TB/ERR"))), fmt(med(vals("tabpfn", s, "GLG-H/ERR")))]
        for nm in cols:
            v = med(vals(nm, s, "TPFN-HR/ERR"))
            row.append(fmt(v) if np.isfinite(v) else "--")
            if np.isfinite(v):
                M.put(f"models/contam/m{m}/{nm}/ERR", v)
        M.put(f"models/contam/m{m}/classic/ERR", med(vals("tabpfn", s, "Robust-TB/ERR")))
        M.put(f"models/contam/m{m}/GLG/ERR", med(vals("tabpfn", s, "GLG-H/ERR")))
        rows.append(row)
        for nm in cols:
            if nm == "tabpfn":
                continue
            a, b = vals("tabpfn", s, "TPFN-HR/ERR"), vals(nm, s, "TPFN-HR/ERR")
            common = sorted(set(a) & set(b))
            if common:
                pairs.append((f"m={m} contaminated, TPFN-HR: {MODEL_LABEL[nm]} vs TabPFN", [b[r] for r in common],
                              [a[r] for r in common], f"models/test/contam/m{m}/{nm}"))
    # gross errors
    rows.append([f"\\multicolumn{{{3 + len(cols)}}}{{l}}{{\\emph{{$10\\sigma$ gross errors (Tail-TPFN; classical: measurement test; GLG: Tail-GLG)}}}}"])
    for m in (1, 3):
        s = sk(m, "all", "gauss", ge=10)
        for key, lab in (("FA", "false alarms"), ("LOC_red", "loc., redundant"), ("POWER_nonred", "power, non-red.")):
            row = [f"$m={m}$, {lab}", fmt(med(vals("tabpfn", s, f"MT-oracle/{key}"))), fmt(med(vals("tabpfn", s, f"Tail-GLG/{key}")))]
            for nm in cols:
                v = med(vals(nm, s, f"Tail-TPFN/{key}"))
                row.append(fmt(v) if np.isfinite(v) else "--")
                if np.isfinite(v):
                    M.put(f"models/ge10/m{m}/{nm}/{key}", v)
            M.put(f"models/ge10/m{m}/MT/{key}", med(vals("tabpfn", s, f"MT-oracle/{key}")))
            M.put(f"models/ge10/m{m}/GLG/{key}", med(vals("tabpfn", s, f"Tail-GLG/{key}")))
            rows.append(row)
            if key == "LOC_red":
                for nm in cols:
                    if nm == "tabpfn":
                        continue
                    a, b = vals("tabpfn", s, f"Tail-TPFN/{key}"), vals(nm, s, f"Tail-TPFN/{key}")
                    common = sorted(set(a) & set(b))
                    if common:
                        pairs.append((f"m={m} ge10 localization: {MODEL_LABEL[nm]} vs TabPFN", [b[r] for r in common],
                                      [a[r] for r in common], f"models/test/ge10loc/m{m}/{nm}"))
    # diagnostics of the conditionals (Gaussian noise, m = 1 and 3)
    rows.append([f"\\multicolumn{{{3 + len(cols)}}}{{l}}{{\\emph{{Diagnostics of the conditionals (symmetry defect $\\bar\\delta$, PIT distance)}}}}"])
    for m in (1, 3):
        s = sk(m)
        for key, lab in (("diag/delta", "$\\bar\\delta$"), ("diag/pit_ks", "PIT")):
            row = [f"$m={m}$, {lab}", "", ""]
            for nm in cols:
                v = med(vals(nm, s, key))
                row.append(fmt(v) if np.isfinite(v) else "--")
                if np.isfinite(v):
                    M.put(f"models/diag/m{m}/{nm}/{key.split('/')[1]}", v)
            rows.append(row)
    for nm in cols:
        tt = [v.get("t_extract_obs") for v in R[nm].values() if v.get("t_extract_obs") is not None]
        if tt:
            M.put(f"models/time/{nm}", float(np.median(tt)), 2)
    header = ["Case & Classical & GLG & " + " & ".join(MODEL_LABEL[c] for c in cols)]
    _table(os.path.join(cfg.out_dir, "tab_models.tex"), header, rows, "l" + "c" * (2 + len(cols)))
    # paired tests, Holm within the family of model comparisons
    res = wilcoxon_holm([(lab, np.array(a), np.array(b)) for lab, a, b, _ in pairs])
    trow = []
    for (lab, a, b, key), (_, diff, p) in zip(pairs, res):
        M.put(key + "/diff", diff)
        M.put(key + "/p", fmt_p(p).strip("$"))
        trow.append([lab, fmt(diff), fmt_p(p)])
    _table(os.path.join(cfg.out_dir, "tab_tests_models.tex"),
           ["Comparison & Median $\\Delta$ & $p_{\\mathrm{Holm}}$"], trow, "lcc")
    M.write(os.path.join(cfg.out_dir, "macros_models.tex"), os.path.join(cfg.out_dir, "macro_keys_models.txt"))
    _fig_models(cfg, R, cols, sk, M)
    return M


def _fig_models(cfg, R, cols, sk, M):
    plt = _plt()
    ni = [HeatExchangerNetwork(m).nonlinearity_index(n=2000, seed=11, n_hist=cfg.n_hist)[0] for m in E9_RANGES]
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.5), sharey=False)
    sty = {"tabpfn": ("#0072B2", "o", "-"), "kumo-small": ("#D55E00", "s", "-"), "tabiclv2": ("#009E73", "^", "-"),
           "kumo-large": ("#CC79A7", "D", ""), "GLG": ("#999999", "v", "--"), "classic": ("#000000", "x", ":")}
    for ax, (reg, meth, glg, classic, title) in zip(axs, (("all", "TPFN-H", "GLG-H", "WLS-AM", "All balances"),
                                                       ("mass", "TPFN-H", "GLG-H", "WLS-AM", "Mass balances only"),
                                                       ("mf", "TPFN-MF", "GLG-MF", "IPCA", "No balances"))):
        lines = [("classic", "tabpfn", classic, "WLS" if reg != "mf" else "IPCA"), ("GLG", "tabpfn", glg, "GLG")]
        lines += [(nm, nm, meth, MODEL_LABEL[nm]) for nm in cols]
        for sty_key, src, key, lab in lines:
            xs, md, lo, hi = [], [], [], []
            for m, x in zip(E9_RANGES, ni):
                s = sk(m, "mass" if reg == "mass" else "all")
                v = [r[f"{key}/ERR"] for (ss, _), r in R[src].items() if ss == s and f"{key}/ERR" in r]
                if v:
                    xs.append(x); md.append(np.median(v)); lo.append(np.percentile(v, 25)); hi.append(np.percentile(v, 75))
            if not xs:
                continue
            c, mk, ls = sty[sty_key]
            md, lo, hi = map(np.array, (md, lo, hi))
            ax.errorbar(xs, md, yerr=[md - lo, hi - md], color=c, marker=mk, ms=3.5, lw=1.2, ls=ls or "none", capsize=2, label=lab)
        ax.axhline(1.0, color="k", lw=0.6, ls=":")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Nonlinearity index NI")
    axs[0].set_ylabel("ERR")
    axs[2].legend(fontsize=6.5, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(cfg.fig_dir, "fig_models.pdf"))
    fig.savefig(os.path.join(cfg.fig_dir, "fig_models.png"), dpi=150)
    plt.close(fig)

def _fig_e9(cfg, runs, main, M):
    plt = _plt()
    ni = [float(M.d.get(f"e9/m{m}/NI", "nan")) for m in main]
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.6), sharey=True)
    col = {**COLORS, "GLG-MF": "#E69F00", "KNN-MF": "#7f7f7f", "KNN-H": "#7f7f7f"}
    for ax, panel in zip(axs, ("mf", "mass")):
        lines = (("IPCA", "all", "-"), ("GLG-MF", "all", "-"), ("KNN-MF", "all", "-"), ("TPFN-MF", "all", "-")) \
            if panel == "mf" else (("WLS-AM", "mass", "-"), ("GLG-H", "mass", "-"), ("TPFN-H", "mass", "-"),
                                   ("TPFN-H", "all", "--"))
        for meth, kn, ls in lines:
            med, lo, hi = map(np.array, zip(*[_med(_e9(runs, m, kn, "gauss"), f"{meth}/ERR") for m in main]))
            lab = meth if panel == "mf" else f"{meth} ({'all' if kn == 'all' else 'mass only'})"
            ax.errorbar(ni, med, yerr=[med - lo, hi - med], marker="o", ms=3, capsize=2, label=lab,
                        color=col.get(meth, "k"), linestyle=ls)
        ax.axhline(1.0, color="k", lw=0.6, ls=":")
        ax.set_xlabel("Nonlinearity index NI ($\\sigma$ units)")
        ax.set_title("Model-free" if panel == "mf" else "Hybrid, mass balances only", fontsize=9)
        ax.legend(frameon=False, fontsize=7)
    axs[0].set_ylabel("Error reduction ratio (ERR)")
    fig.savefig(os.path.join(cfg.fig_dir, "fig_e9.pdf"))
    fig.savefig(os.path.join(cfg.fig_dir, "fig_e9.png"), dpi=150)
    plt.close(fig)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 150, "savefig.bbox": "tight"})
    return plt


COLORS = {"MT-oracle": "#555555", "MT-AM": "#1f77b4", "MT-TPFN": "#2ca02c", "Tail-TPFN": "#d62728",
          "Tail-GLG": "#9467bd", "GLG-H": "#E69F00",
          "WLS-oracle": "#555555", "WLS-AM": "#1f77b4", "IPCA": "#9467bd", "TPFN-H": "#2ca02c",
          "TPFN-MF": "#d62728", "WLS-cov": "#ff7f0e", "Robust-TB": "#8c564b", "TPFN-HR": "#17becf",
          "TPFN-H-inv": "#2ca02c"}


def _fig_e3(cfg, runs, geds):
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6))
    g = np.array([3, 5, 10])
    for m in geds:
        for ax, key in zip(axes, ("POWER", "LOC")):
            med, lo, hi = zip(*[_med(_sel(runs, gen="flowsheet", S=16, noise="gauss", ge=x), f"{m}/{key}")
                                for x in g])
            med, lo, hi = map(np.array, (med, lo, hi))
            ax.errorbar(g, med, yerr=[med - lo, hi - med], marker="o", ms=3, capsize=2,
                        label=m, color=COLORS[m])
    for ax, t in zip(axes, ("Detection power", "Localization accuracy")):
        ax.set_xlabel(r"Bias magnitude $\delta/\sigma$")
        ax.set_ylabel(t)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xticks(g)
    axes[1].legend(frameon=False, fontsize=7, loc="lower right")
    fig.savefig(os.path.join(cfg.fig_dir, "fig_e3.pdf"))
    fig.savefig(os.path.join(cfg.fig_dir, "fig_e3.png"), dpi=150)
    plt.close(fig)


def _fig_e6(cfg, runs, M):
    plt = _plt()
    sizes = sorted({r["spec"].get("n_hist", cfg.n_hist) for r in _sel(runs, gen="flowsheet", S=16, noise="gauss", ge=0)
                    if "fd_step" not in r["spec"]})
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for m in ("WLS-oracle", "WLS-AM", "GLG-H", "TPFN-H", "IPCA", "TPFN-MF"):
        med, lo, hi = [], [], []
        for n in sizes:
            rr = [r for r in _sel(runs, gen="flowsheet", S=16, noise="gauss", ge=0)
                  if r["spec"].get("n_hist", cfg.n_hist) == n and "fd_step" not in r["spec"]]
            a, b_, c = _med(rr, f"{m}/ERR")
            med.append(a); lo.append(b_); hi.append(c)
            M.put(f"E6/n{n}/{m}/ERR", a)
        med, lo, hi = map(np.array, (med, lo, hi))
        ax.errorbar(sizes, med, yerr=[med - lo, hi - med], marker="o", ms=3, capsize=2, label=m,
                    color=COLORS[m], linestyle="--" if m.endswith("-inv") else "-")
    ax.set_xscale("log")
    ax.set_xlabel("Historical rows $n$")
    ax.set_ylabel("Error reduction ratio (ERR)")
    ax.legend(frameon=False, fontsize=7)
    fig.savefig(os.path.join(cfg.fig_dir, "fig_e6.pdf"))
    fig.savefig(os.path.join(cfg.fig_dir, "fig_e6.png"), dpi=150)
    plt.close(fig)


def figure_bar_distribution(cfg: Config, var_index: int = 0):
    """Real-data illustration of one TabPFN conditional:
    (a) central part with the quantile-matched and moment-matched Gaussians,
    (b) bucket probabilities over the full support (log scale).
    Writes figures/fig_bar.pdf/.png and results/macros_bar.tex."""
    os.makedirs(cfg.fig_dir, exist_ok=True)
    os.makedirs(cfg.out_dir, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    sysm = LinearNetwork(8, np.random.default_rng(1000))
    X = sysm.sample_states(cfg.n_hist + 1, rng, "gauss_state")
    sigma = 0.02 * X.mean(0)
    E, _ = noise(X, sigma, "gauss", rng)
    Yall = X + E
    H, y = Yall[:-1], Yall[-1]
    i = var_index
    others = [j for j in range(sysm.d) if j != i]
    model = make_backend(cfg, cfg.seed).fit(H[:, others], H[:, i])
    hist = model.predict_hist(y[others][None, :])
    med, sc, _, _, tail = hist.robust()
    m_mom, v_mom, _, k_mom = hist.moments()
    nu, s_, mm, sm = med[0], sc[0], m_mom[0], math.sqrt(v_mom[0])
    p, w, mid = hist.p[0], hist.w, hist.mid
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
    sel = np.abs(mid - nu) <= 5 * s_
    ax[0].bar(mid[sel], (p / w)[sel], width=w[sel], color="#BBBBBB", edgecolor="none",
              label="TabPFN buckets")
    xx = np.linspace(nu - 7 * s_, nu + 5 * s_, 400)
    ax[0].plot(xx, stats.norm.pdf(xx, nu, s_), color="#0072B2", lw=1.6, label="quantile-matched")
    ax[0].plot(xx, stats.norm.pdf(xx, mm, sm), color="#D55E00", lw=1.6, ls="--", label="moment-matched")
    ax[0].axvline(y[i], color="k", lw=0.8, ls=":")
    ax[0].set_xlabel(f"$y_{{{i + 1}}}$ (conditional on the other sensors)")
    ax[0].set_ylabel("density")
    ax[0].legend(frameon=False, fontsize=6.5, loc="upper left")
    ax[0].set_title("(a) central part", fontsize=8, loc="left")
    z = (mid - nu) / s_
    ax[1].scatter(z, np.log10(np.maximum(p, 1e-300)), s=2, color="#555555")
    ax[1].axvspan(-4, 4, color="#0072B2", alpha=0.12, lw=0)
    ax[1].set_xscale("symlog", linthresh=4)
    ticks = [t for t in (-1000, -10, 0, 10, 1000) if abs(t) <= max(10, np.abs(z).max())]
    ax[1].set_xticks(ticks)
    ax[1].set_xticklabels([str(t) for t in ticks])
    ax[1].minorticks_off()
    ax[1].text(0, ax[1].get_ylim()[0], r"$\pm 4s_i$", ha="center", va="bottom", fontsize=7, color="#0072B2")
    ax[1].set_xlabel(r"$(y-\nu_i)/s_i$ (bucket centre)")
    ax[1].set_ylabel(r"$\log_{10}$ bucket probability")
    ax[1].set_title("(b) full support", fontsize=8, loc="left")
    fig.savefig(os.path.join(cfg.fig_dir, "fig_bar.pdf"))
    fig.savefig(os.path.join(cfg.fig_dir, "fig_bar.png"), dpi=150)
    plt.close(fig)
    far = np.abs(z) > 10
    out4 = np.abs(z) > 4
    vals = {"bar/varratio": v_mom[0] / s_ ** 2, "bar/kurt": k_mom[0], "bar/tail4": tail[0],
            "bar/farmass": float(p[far].sum()), "bar/zmax": float(np.abs(z).max()),
            # contribution of the buckets beyond +-4 s_i to Var/s_i^2 (omega * L^2)
            "bar/farvar": float((p[out4] * z[out4] ** 2).sum()),
            "bar/nbuckets": str(len(p))}
    with open(os.path.join(cfg.out_dir, "macros_bar.tex"), "w") as f:
        f.write("% Auto-generated by tabpfn_dr.py -- do not edit.\n")
        for k, v in vals.items():
            if not isinstance(v, str):
                if abs(v) < 1e-2 or abs(v) >= 1e4:
                    mant, ex = f"{v:.1e}".split("e")
                    v = f"{mant}\\times10^{{{int(ex)}}}"
                else:
                    v = fmt(v)
            f.write(f"\\expandafter\\def\\csname res@{k}\\endcsname{{{v}}}\n")
    return vals


def figure_identification(cfg: Config, reps: int = 10, trials: int = 5):
    """Controlled check of the inverse-route bound without TabPFN: the exact precision matrix of an
    E1 network and of an E2 flowsheet (d = 16) is perturbed by a random symmetric
    error of whitened spectral norm eps, and the noise variances are identified by
    the forward and by the inverse route.  Writes figures/fig_ident.pdf/.png and
    results/macros_ident.tex."""
    os.makedirs(cfg.fig_dir, exist_ok=True)
    os.makedirs(cfg.out_dir, exist_ok=True)
    grid = np.array([0.001, 0.003, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3])
    cases = (("gauss_state", "E1 linear-Gaussian network"), ("flowsheet", "E2 flowsheet"))
    rng = np.random.default_rng(cfg.seed + 17)
    out, kap, pnrs = {}, {}, {}
    for gen, _ in cases:
        res = {(e, r): [] for e in grid for r in ("fwd", "inv")}
        kk, pp = [], []
        for rep in range(reps):
            sysm = LinearNetwork(16, np.random.default_rng(1000 + rep))
            A = sysm.A
            if gen == "gauss_state":
                x0 = sysm.sample_states(1, np.random.default_rng(0), "base")[0]
                Nb = linalg.null_space(A)
                Sx = (0.10 * x0.mean()) ** 2 * Nb @ Nb.T
                sigma = 0.02 * x0
            else:
                X = sysm.sample_states(20000, rng, "flowsheet")
                Sx = np.cov(X.T)
                sigma = 0.02 * X.mean(0)
            Sy = Sx + np.diag(sigma ** 2)
            Lam = np.linalg.inv(Sy)
            floor = 1.0 / safe_eigh(Sy, values_only=True).max()
            kk.append(float(safe_eigh(Sx / np.outer(sigma, sigma), values_only=True).max()))
            pp.append(float(np.median(np.diag(Sx) / sigma ** 2)))
            for e in grid:
                for _ in range(trials):
                    Z = rng.normal(size=Lam.shape)
                    Z = 0.5 * (Z + Z.T)
                    Z *= e / np.linalg.norm(Z, 2)
                    Lh = Lam + Z / np.outer(sigma, sigma)
                    P, *_ = nearest_pd(Lh, floor)
                    s2 = 1.0 / np.diag(P)
                    for name, fun in (("fwd", noise_ratio_forward), ("inv", shrinkage_from_precision)):
                        rho = fun(P, A, s2)
                        res[(e, name)].append(np.median(np.abs(np.log(rho * s2 / sigma ** 2))))
        out[gen], kap[gen], pnrs[gen] = res, float(np.median(kk)), float(np.median(pp))
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=True)
    for ax, (gen, title) in zip(axes, cases):
        for name, lab, col, ls in (("inv", "inverse route", "#D55E00", "--"), ("fwd", "forward route", "#0072B2", "-")):
            q = np.array([np.percentile(out[gen][(e, name)], (25, 50, 75)) for e in grid])
            ax.plot(grid, q[:, 1], color=col, ls=ls, marker="o", ms=3, label=lab)
            ax.fill_between(grid, q[:, 0], q[:, 2], color=col, alpha=0.15, lw=0)
        ax.axvline(1.0 / (1.0 + kap[gen]), color="#555555", lw=0.8, ls=":")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"whitened precision error $\epsilon$")
        ax.set_title(f"{title} (median PNR {pnrs[gen]:.0f})", fontsize=8, loc="left")
    axes[0].set_ylabel(r"noise-variance log-error $\epsilon_{\sigma^2}$")
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.savefig(os.path.join(cfg.fig_dir, "fig_ident.pdf"))
    fig.savefig(os.path.join(cfg.fig_dir, "fig_ident.png"), dpi=150)
    plt.close(fig)
    M = Macros()
    for gen, tag in (("gauss_state", "E1"), ("flowsheet", "E2")):
        M.put(f"idsim/{tag}/kappa", kap[gen], 1)
        M.put(f"idsim/{tag}/pnr", pnrs[gen], 1)
        for e in (0.01, 0.03, 0.1):
            for name in ("fwd", "inv"):
                M.put(f"idsim/{tag}/e{e}/{name}", float(np.median(out[gen][(e, name)])))
    M.put("idsim/reps", str(reps))
    M.put("idsim/trials", str(trials))
    path = os.path.join(cfg.out_dir, "macros_ident.tex")
    with open(path, "w") as f:
        f.write("% Auto-generated by tabpfn_dr.py -- do not edit.\n")
        for k in sorted(M.d):
            f.write(f"\\expandafter\\def\\csname res@{k}\\endcsname{{{M.d[k]}}}\n")
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--backend", default="tabpfn")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    cfg = Config.quick(backend=a.backend) if a.quick else Config(backend=a.backend)
    runs = run_all(cfg, only=a.only)
    write_outputs(cfg, runs)
    figure_bar_distribution(cfg)
    figure_identification(cfg)
    print("done:", len(runs), "runs")
