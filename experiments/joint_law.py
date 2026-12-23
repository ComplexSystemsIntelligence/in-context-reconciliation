"""One-variable conditionals against an explicit joint law from the same network.

Both use the small EpICL model (https://github.com/ElSacho/EpICL) with one
ensemble member, on the heat-exchanger study with Gaussian noise.

  conditionals  d = 16 full conditionals p(y_i | y_-i), the method of this package
  joint         chain rule p(y) = prod_k p(y_k | y_<k) along two random orderings,
                combined in local Gaussian form (coherent, positive definite) and averaged

Usage: python experiments/joint_law.py --weights <folder> --out runs_joint --reps 10
The folder holds kumo-small.safetensors and epicl-small/{model.safetensors,config.json}.
"""
import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import tabpfn_dr as T

warnings.filterwarnings("ignore")
LEVELS = np.arange(1, 1000) / 1000


def network(weights, seed):
    from epicl import EpICLRegressor

    return EpICLRegressor(size="small", n_estimators=1, kv_cache=True, weights=weights,
                          device="cpu", random_state=int(seed) % 2**31)


class Backend:
    def __init__(self, weights, seed):
        self.weights, self.seed = weights, seed

    def fit(self, X, y):
        self.model = network(self.weights, self.seed).fit(X, y)
        return self

    def predict_hist(self, Xq):
        return T.QHist(self.model.predict_quantiles(Xq, LEVELS), LEVELS)


def data(m, rep):
    """The same systems, history and test observations as tabpfn_dr.one_run."""
    spec, cfg = T._hen_spec(m, "mass"), T.Config()
    base = {k: v for k, v in spec.items() if k not in ("n_hist", "fd_step", "known", "reps")}
    digest = hashlib.sha1(json.dumps(base, sort_keys=True).encode()).hexdigest()[:6]
    seed = cfg.seed + 7919 * rep + int(digest, 16)
    a, b = np.random.default_rng(seed), np.random.default_rng(seed + 1)
    S = {k: T.make_system(T._hen_spec(m, k), np.random.default_rng(1000 + rep)) for k in ("mass", "all")}
    X = S["mass"].sample_states(max(T.N_HIST_MAX, cfg.n_hist), a, "flowsheet")
    s = S["mass"].sigma.copy()
    H = (X + T.noise(X, s, "gauss", a)[0])[: cfg.n_hist]
    Xt = S["mass"].sample_states(cfg.n_test, b, "flowsheet")
    return S, s, H, Xt, Xt + T.noise(Xt, s, "gauss", b)[0], seed


def chain(H, Y, seed, order, weights):
    """Local precision matrices and scores of the chain-rule joint law at every row of Y."""
    n, d = Y.shape
    h = T.global_conditional_scale(H)
    L, score = np.zeros((n, d, d)), np.zeros((n, d))
    for k, i in enumerate(order):
        b = np.zeros((n, d))
        b[:, i] = 1
        if k == 0:
            nu, s2 = np.full(n, H[:, i].mean()), np.full(n, H[:, i].var())
        else:
            pa = list(order[:k])
            model, B = network(weights, seed + i).fit(H[:, pa], H[:, i]), Y[:, pa]
            blocks = [B]
            for j in range(k):
                for sign in (1, -1):
                    Z = B.copy()
                    Z[:, j] += sign * h[pa[j]]
                    blocks.append(Z)
            Q = model.predict_quantiles(np.vstack(blocks), [0.1587, 0.5, 0.8413])
            nu, s2 = Q[:n, 1], ((Q[:n, 2] - Q[:n, 0]) / 2) ** 2
            for j in range(k):
                up = Q[(1 + 2 * j) * n:(2 + 2 * j) * n, 1]
                down = Q[(2 + 2 * j) * n:(3 + 2 * j) * n, 1]
                b[:, pa[j]] = -(up - down) / (2 * h[pa[j]])
        r = Y[:, i] - nu
        L += b[:, :, None] * b[:, None, :] / s2[:, None, None]
        score += b * (r / s2)[:, None]
    return L, score


def errors(S, s, Xt, Y, L, score, k=3):
    """Error reduction ratio with all, only the mass, or no balances."""
    raw, out = (((Y - Xt) / s) ** 2).sum(), {}
    s2 = 1 / np.einsum("tii->ti", L)
    rho = np.clip(s**2 / s2, 1e-4, 1)
    for tag, system in S.items():
        X = np.array([T.tpfn_hybrid(Y[t], s2[t] * score[t], s2[t], rho[t], system) for t in range(len(Y))])
        out[tag] = float((((X - Xt) / s) ** 2).sum() / raw)
    X = np.array([T.model_free(Y[t], s2[t] * score[t], s2[t], L[t], k, rho[t])[0] for t in range(len(Y))])
    out["none"] = float((((X - Xt) / s) ** 2).sum() / raw)
    return out


def run(m, rep, weights):
    t0 = time.time()
    S, s, H, Xt, Y, seed = data(m, rep)
    P = np.linalg.inv(np.cov(H.T))
    res = {"m": m, "rep": rep,
           "linear": errors(S, s, Xt, Y, np.repeat(P[None], len(Y), 0), (Y - H.mean(0)) @ P)}
    T.make_backend = lambda cfg, sd: Backend(weights, sd)
    cfg = T.Config(backend="epicl", tabpfn_version="epicl-small", n_estimators=1)
    a, b = (T.one_run(T._hen_spec(m, k), cfg, rep) for k in ("all", "mass"))
    res["conditionals"] = {"all": a["TPFN-H/ERR"], "mass": b["TPFN-H/ERR"], "none": b["TPFN-MF/ERR"]}
    c = [chain(H, Y, seed, np.random.default_rng(77 + o).permutation(16), weights) for o in range(2)]
    res["order_1"], res["order_2"] = (errors(S, s, Xt, Y, *x) for x in c)
    res["joint"] = errors(S, s, Xt, Y, (c[0][0] + c[1][0]) / 2, (c[0][1] + c[1][1]) / 2)
    return {**res, "seconds": time.time() - t0}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", default="runs_joint")
    ap.add_argument("--reps", type=int, default=10)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for rep in range(a.reps):
        for m in (3, 2):
            f = Path(a.out) / f"joint_{m}_{rep}.json"
            if not f.exists():
                f.write_text(json.dumps(run(m, rep, a.weights)))
                print(f.name, flush=True)
