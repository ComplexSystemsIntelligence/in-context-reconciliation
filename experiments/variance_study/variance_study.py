"""Error-variance estimation and monitoring with the local precision matrices of a
tabular foundation model.

Alternating scheme (one window of measurements):
  0. start from the specified variances sigma0^2 (datasheet);
  1. reconcile every measurement with the current variances (TPFN-H);
  2. linearize the balances at the reconciled values, A_t = dg/dx(x_t);
  3. local estimate per measurement from the forward identity Lambda_t Sigma A_t' = A_t';
  4. pooled estimate: median over the window of the local estimates;
  repeat 1-4 until the pooled variances stop changing.
Variables that enter no balance keep their specified variance (not identifiable).
Covariances: least squares of the pooled forward identity over symmetric Sigma."""
import numpy as np, hashlib, json
from scipy import optimize
import tabpfn_dr as T


def data_like_one_run(spec, cfg, rep):
    """Exactly the data of T.one_run (same seeds): history H, test measurements Y, truth Xt, sigma."""
    base = {k: v for k, v in spec.items() if k not in ("n_hist", "fd_step", "known", "reps")}
    seed = cfg.seed + 7919 * rep + int(hashlib.sha1(json.dumps(base, sort_keys=True).encode()).hexdigest()[:6], 16)
    rng_h, rng_t, rng_g = (np.random.default_rng(seed + i) for i in range(3))
    sysm = T.make_system(spec, np.random.default_rng(1000 + rep))
    kind = "gauss_state" if spec["gen"] == "gauss_state" else "flowsheet"
    n_hist = spec.get("n_hist", cfg.n_hist)
    Xh_all = sysm.sample_states(max(T.N_HIST_MAX, n_hist), rng_h, kind)
    sigma = sysm.sigma.copy() if hasattr(sysm, "sigma") else 0.02 * Xh_all.mean(0)
    Eh_all, _ = T.noise(Xh_all, sigma, spec["noise"], rng_h)
    H = (Xh_all + Eh_all)[:n_hist]
    Xt = sysm.sample_states(cfg.n_test, rng_t, kind)
    Et, Vt = T.noise(Xt, sigma, spec["noise"], rng_t)
    return sysm, H, Xt, Xt + Et, sigma, Vt, seed


def identifiable(sysm, Y):
    """Variables that enter at least one (reduced, linearized) balance."""
    A = np.mean([sysm.J(y) for y in Y], 0)
    return np.abs(A).sum(0) > 1e-10 * np.abs(A).max()


def local_rho(L, A, s2):
    return T.noise_ratio_forward(L, A, s2)


def estimate_variances(loc, Y, sysm, s2_spec, floor, iters=5, tol=1e-3):
    """Alternating pooled estimate.  Returns pooled variances, per-measurement local
    variances (n x d) of the last pass and the number of passes."""
    n, d = Y.shape
    ident = identifiable(sysm, Y)
    Ls = [T.precision(loc["var"][t], loc["beta"][t], floor)[0] for t in range(n)]
    s2_cur = s2_spec.copy()
    hist = [s2_cur.copy()]
    for it in range(iters):
        loc_var = np.empty((n, d))
        for t in range(n):
            r = Y[t] - loc["mu"][t]
            rho_c = np.clip(s2_cur / loc["var"][t], 1e-4, 1.0)
            xh = T.tpfn_hybrid(Y[t], r, loc["var"][t], rho_c, sysm)
            A = sysm.J(xh)
            loc_var[t] = local_rho(Ls[t], A, loc["var"][t]) * loc["var"][t]
        new = np.where(ident, np.median(loc_var, 0), s2_spec)
        change = np.max(np.abs(np.log(new / s2_cur)))
        s2_cur = new; hist.append(new.copy())
        if change < tol:
            break
    return s2_cur, loc_var, it + 1, ident, np.array(hist)


def estimate_covariance(loc, Y, sysm, s2_diag, floor, X_rec, pairs=None):
    """Pooled forward identity over symmetric Sigma: min sum_t ||D_t(L_t S A_t' - A_t')||^2,
    rows scaled by the conditional scales.  Returns Sigma and the rank of the design."""
    n, d = Y.shape
    iu = np.triu_indices(d)
    rows, rhs = [], []
    for t in range(n):
        L = T.precision(loc["var"][t], loc["beta"][t], floor)[0]
        A = sysm.J(X_rec[t]); A = A / np.linalg.norm(A, axis=1, keepdims=True)
        s = np.sqrt(loc["var"][t])
        # L S A' = A'  ->  for each (p, q, j): sum_m L[p, m] S[m, q] A[j, q] ... linear in S
        for j in range(A.shape[0]):
            for p in range(d):
                coef = np.zeros((d, d))
                coef += np.outer(L[p], A[j])          # d/dS[m,q] of (L S A')[p, j] = L[p,m] A[j,q]
                cs = coef + coef.T - np.diag(np.diag(coef))
                rows.append(cs[iu] * s[p]); rhs.append(A[j, p] * s[p])
    M = np.array(rows); b = np.array(rhs)
    if pairs is not None:                      # restricted model: variances + listed covariances
        keep = np.array([(i == j) or ((i, j) in pairs) or ((j, i) in pairs) for i, j in zip(*iu)])
        sol = np.zeros(len(keep)); sol[keep] = np.linalg.lstsq(M[:, keep], b, rcond=None)[0]
        S = np.zeros((d, d)); S[iu] = sol; S = S + S.T - np.diag(np.diag(S))
        return S, int(np.linalg.matrix_rank(M[:, keep])), int(keep.sum())
    sol, *_ = np.linalg.lstsq(M, b, rcond=None)
    S = np.zeros((d, d)); S[iu] = sol; S = S + S.T - np.diag(np.diag(S))
    return S, int(np.linalg.matrix_rank(M)), len(iu[0])


def classical_cross(Y, sysm, X_rec):
    """Global cross-covariance identity Cov(y, g(y)) = Sigma Abar' (no network)."""
    R = np.array([sysm.g(y) for y in Y]); A = np.mean([sysm.J(x) for x in X_rec], 0)
    C = (Y - Y.mean(0)).T @ (R - R.mean(0)) / (len(Y) - 1)
    den = (A.T ** 2).sum(1)
    return np.where(den > 1e-12, np.maximum((C * A.T).sum(1) / np.maximum(den, 1e-300), 1e-12), np.nan)
