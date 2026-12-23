"""Reconcile your own data: one call around the functions of `tabpfn_dr`."""
from dataclasses import dataclass

import numpy as np

import tabpfn_dr as T


@dataclass
class Result:
    corrected: np.ndarray    # reconciled values, one row per reading
    predicted: np.ndarray    # what the other sensors predict (conditional median)
    scale: np.ndarray        # uncertainty of that prediction
    p_value: np.ndarray      # two-sided tail probability of every reading
    faulty: np.ndarray       # index of the suspected sensor, -1 if none


def reconcile(history, readings, sigma, A=None, c=None, backend="tabpfn", alpha=0.05, seed=0):
    """Correct `readings` with the plant `history` as context.

    history   (n, d) past measurements from normal operation
    readings  (t, d) measurements to correct
    sigma     (d,) standard deviations of the sensors, from their specification
    A, c      known linear balances A x = c; leave out if none is known, in which
              case each reading is moved towards the prediction and no balance is imposed
    backend   "tabpfn" (needs the tabpfn package) or "lingauss" (linear fit, no download)
    """
    H, Y = np.asarray(history, float), np.atleast_2d(np.asarray(readings, float))
    s = np.asarray(sigma, float)
    loc = T.extract_local(H, Y, T.Config(backend=backend), seed, slopes=False)
    r = Y - loc["mu"]
    rho = np.clip(s**2 / loc["var"], 1e-4, 1.0)
    X = Y - rho * r
    if A is not None:
        A = np.atleast_2d(A)
        c = np.zeros(len(A)) if c is None else np.asarray(c, float)
        X = np.array([T.wls(x, A, c, np.diag(q)) for x, q in zip(X, rho * loc["var"])])
    p = 2 * np.minimum(loc["cdf"], 1 - loc["cdf"])
    z = r / np.sqrt(loc["var"])
    flags = [T.tail_test(f, q, alpha) for f, q in zip(loc["cdf"], z)]
    return Result(X, loc["mu"], np.sqrt(loc["var"]), p, np.array([i if hit else -1 for hit, i in flags]))
