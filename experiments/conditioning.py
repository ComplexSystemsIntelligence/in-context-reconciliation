"""Conditioning of the forward identity Lambda Sigma A' = A'.

Random linear networks with d = 16 variables and k balances. The local
precision matrix is perturbed by a symmetric error of prescribed whitened
spectral norm eps, and the noise variances are recovered from the forward
identity by least squares. Reported: median relative error of the variances.

Usage: python conditioning.py [out.csv]
"""
import sys

import numpy as np


def forward_variances(L, A):
    d = L.shape[0]
    M = np.stack([np.outer(L[:, i], A[:, i]).ravel() for i in range(d)], axis=1)
    return np.linalg.lstsq(M, A.T.ravel(), rcond=None)[0]


def one(d, k, ratio, eps, rng):
    A = np.linalg.qr(rng.normal(size=(d, k)))[0].T            # balances
    N = np.linalg.svd(A)[2][k:].T                             # directions along them
    s2 = rng.uniform(0.5, 2.0, d)                             # noise variances
    P = ratio * N @ N.T                                       # process covariance
    L = np.linalg.inv(P + np.diag(s2))
    E = rng.normal(size=(d, d))
    E = (E + E.T) / 2
    E *= eps / np.linalg.norm(E, 2)                           # whitened error
    W = np.diag(s2 ** -0.5)
    v = forward_variances(L + W @ E @ W, A)
    return np.median(np.abs(v - s2) / s2)


def main(out=None, reps=200):
    rows = ["d,k,process_to_noise,eps,median_relative_error"]
    for k in (8, 3):
        for ratio in (1, 3, 10, 30, 100, 1000):
            rng = np.random.default_rng(2026)
            for eps in (0.0, 0.03):
                e = [one(16, k, ratio, eps, rng) for _ in range(reps)]
                rows.append(f"16,{k},{ratio},{eps},{np.median(e):.6g}")
    print("\n".join(rows))
    if out:
        open(out, "w").write("\n".join(rows) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:2])
