"""Plant-fitted nonlinear conditionals in place of the pretrained network.

Runs the heat-exchanger study (Gaussian noise, m = 1, 2, 3, all or only the
mass balances known) with a quadratic ridge regression and with a Gaussian
process. Finished runs are skipped.

Usage: python experiments/nonlinear_baselines.py --out runs_nonlinear --reps 20
"""
import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from scipy import stats

import tabpfn_dr as T

warnings.filterwarnings("ignore")


class Gaussian:
    """Regression model with a Gaussian predictive law on a fine grid."""

    def __init__(self, cfg=None, seed=0):
        pass

    def _grid(self, y):
        self.borders = np.linspace(y.min() - 6 * y.std(), y.max() + 6 * y.std(), 2001)

    def predict_hist(self, Xq):
        mu, sd = self.mean_sd(Xq)
        cdf = stats.norm.cdf((self.borders[None] - mu[:, None]) / sd[:, None])
        return T.Hist(self.borders, np.maximum(np.diff(cdf, axis=1), 1e-300))


class QuadraticRidge(Gaussian):
    """All linear and quadratic terms; penalty by leave-one-out cross-validation."""

    def _features(self, X):
        Z = (X - self.m) / self.s
        i, j = np.triu_indices(Z.shape[1])
        return np.hstack([Z, Z[:, i] * Z[:, j]])

    def fit(self, X, y):
        self._grid(y)
        self.m, self.s = X.mean(0), X.std(0)
        F = self._features(X)
        self.fm, self.fs = F.mean(0), F.std(0)
        U, S, Vt = np.linalg.svd((F - self.fm) / self.fs, full_matrices=False)
        self.ym = y.mean()
        r = y - self.ym
        a, n, best = U.T @ r, len(y), None
        for lam in np.logspace(-6, 4, 41):
            f = S**2 / (S**2 + lam)
            leverage = (U**2) @ f + 1 / n
            cv = np.mean(((r - U @ (f * a)) / (1 - leverage)) ** 2)
            if best is None or cv < best[0]:
                best = (cv, lam)
        self.sd = np.sqrt(best[0])
        self.w = Vt.T @ (S / (S**2 + best[1]) * a)
        return self

    def mean_sd(self, Xq):
        mu = self.ym + ((self._features(Xq) - self.fm) / self.fs) @ self.w
        return mu, np.full(len(mu), self.sd)


class GaussianProcess(Gaussian):
    """Linear plus squared-exponential kernel, fitted by marginal likelihood."""

    def fit(self, X, y):
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel, DotProduct, WhiteKernel

        self._grid(y)
        self.m, self.s = X.mean(0), X.std(0)
        self.ym, self.ys = y.mean(), y.std()
        k = (ConstantKernel(1.0, (1e-4, 1e4)) * DotProduct(1.0, (1e-3, 1e3))
             + ConstantKernel(1.0, (1e-4, 1e4)) * RBF(5.0, (0.5, 100))
             + WhiteKernel(0.05, (1e-6, 2)))
        self.g = GaussianProcessRegressor(k, alpha=1e-9)
        self.g.fit((X - self.m) / self.s, (y - self.ym) / self.ys)
        return self

    def mean_sd(self, Xq):
        m, sd = self.g.predict((Xq - self.m) / self.s, return_std=True)
        return m * self.ys + self.ym, sd * self.ys


MODELS = {"quad": QuadraticRidge, "gp": GaussianProcess}


def job(name, m, known, rep, out):
    f = Path(out) / f"{name}_{m}_{known}_{rep}.json"
    if f.exists():
        return
    os.environ["EXTRACT_CACHE_DIR"] = str(Path(out) / f"cache_{name}")
    T.make_backend = lambda cfg, seed: MODELS[name](cfg, seed)
    t = time.time()
    r = T.one_run(T._hen_spec(m, known), T.Config(backend=name), rep)
    keep = {k: v for k, v in r.items()
            if k.endswith(("/ERR", "/FA")) or k.startswith("diag/") or k == "t_extract"}
    f.write_text(json.dumps({"name": name, "m": m, "known": known, "rep": rep,
                             "t": time.time() - t, **keep}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs_nonlinear")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for name in a.models:
        for rep in range(a.reps):
            for m in (1, 2, 3):
                for known in ("mass", "all"):
                    job(name, m, known, rep, a.out)
                    print(name, m, known, rep, flush=True)
