"""Analysis of the variance study from the cached local conditionals (no network calls)."""
import sys, os, glob, json, numpy as np
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src")]
import tabpfn_dr as T, variance_study as V
CONFIGS = {"hen_m1": T._hen_spec(1), "hen_m3": T._hen_spec(3),
           "e2_gauss": {"gen": "flowsheet", "S": 16, "noise": "gauss"},
           "e2_contam": {"gen": "flowsheet", "S": 16, "noise": "contam"}}

def err_ratio(Xe, Xt, Y, sigma):
    w = 1 / sigma
    return float((((Xe - Xt) * w) ** 2).sum() / (((Y - Xt) * w) ** 2).sum())

def analyse_run(fn, tag, rep, cov=False):
    Z = np.load(fn); spec = CONFIGS[tag]
    sysm = T.make_system(spec, np.random.default_rng(1000 + rep))
    H, Y, Xt, sigma = Z["H"], Z["Y"], Z["Xt"], Z["sigma"]
    loc = {k: Z[k] for k in ("mu", "var", "beta", "cdf", "pdf")}
    n, d = Y.shape
    floor = 1.0 / T.safe_eigh(np.cov(H.T), values_only=True).max()
    s2 = sigma ** 2
    ident = V.identifiable(sysm, Y)
    # local estimates with A at the measurement (one pass) and alternating (A at reconciled values)
    Ls = [T.precision(loc["var"][t], loc["beta"][t], floor)[0] for t in range(n)]
    loc1 = np.array([T.noise_ratio_forward(Ls[t], sysm.J(Y[t]), loc["var"][t]) * loc["var"][t] for t in range(n)])
    pooled, locA, npass, _, hist = V.estimate_variances(loc, Y, sysm, s2, floor)
    pooled1 = np.where(ident, np.median(loc1, 0), s2)
    lg = lambda est: np.log(est[..., ident] / s2[ident])
    out = {"tag": tag, "rep": rep, "n_ident": int(ident.sum()), "d": d, "passes": npass,
           "local_abs": float(np.median(np.abs(lg(loc1)))),            # per measurement, per variable
           "local_bias": float(np.median(lg(loc1))),
           "localA_abs": float(np.median(np.abs(lg(locA)))),
           "pooled1_abs": float(np.median(np.abs(lg(pooled1)))),
           "pooled_abs": float(np.median(np.abs(lg(pooled)))),
           "pooled_bias": float(np.median(lg(pooled)))}
    try:
        am = T.almasy_mah(H, sysm); out["AM_abs"] = float(np.median(np.abs(lg(am))))
    except Exception:
        out["AM_abs"] = np.nan
    cr = V.classical_cross(H, sysm, H); out["cross_abs"] = float(np.nanmedian(np.abs(lg(cr))))
    # reconciliation error with spec, local and pooled variances
    def tpfnH(var_t):
        res = []
        for t in range(n):
            r = Y[t] - loc["mu"][t]; v = var_t[t] if var_t.ndim == 2 else var_t
            v = np.where(ident, v, s2)
            rho = np.clip(v / loc["var"][t], 1e-4, 1.0)
            res.append(T.tpfn_hybrid(Y[t], r, loc["var"][t], rho, sysm))
        return np.array(res)
    out["ERR_TPFNH_spec"] = err_ratio(tpfnH(s2), Xt, Y, sigma)
    out["ERR_TPFNH_local"] = err_ratio(tpfnH(locA), Xt, Y, sigma)
    out["ERR_TPFNH_pooled"] = err_ratio(tpfnH(pooled), Xt, Y, sigma)
    out["ERR_WLS_spec"] = err_ratio(np.array([T.reconcile_known(y, sysm, np.diag(s2)) for y in Y]), Xt, Y, sigma)
    out["ERR_WLS_pooled"] = err_ratio(np.array([T.reconcile_known(y, sysm, np.diag(pooled)) for y in Y]), Xt, Y, sigma)
    if cov:
        Xr = tpfnH(pooled)
        S, rank, npar = V.estimate_covariance(loc, Y, sysm, pooled, floor, Xr)
        dS = np.sqrt(np.abs(np.diag(S))); C = S / np.outer(dS, dS)
        m = np.outer(ident, ident) & ~np.eye(d, dtype=bool)
        out.update(cov_rank=rank, cov_npar=npar, cov_offdiag_corr_med=float(np.median(np.abs(C[m]))))
    out["pooled"] = pooled.tolist(); out["spec"] = s2.tolist(); out["ident"] = ident.tolist()
    return out

if __name__ == "__main__":
    D = sys.argv[1]; rows = []
    for fn in sorted(glob.glob(f"{D}/*_r*.npz")):
        b = os.path.basename(fn)[:-4]; tag, rep = b.rsplit("_r", 1)
        rows.append(analyse_run(fn, tag, int(rep), cov=(rep == "0")))
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()
                          if k not in ("pooled", "spec", "ident")}), flush=True)
    json.dump(rows, open(f"{D}/analysis.json", "w"))


def analyse_corr(fn):
    """Correlated-error scenario: variances, full covariance and restricted (suspected pairs)."""
    Z = np.load(fn); rep = int(os.path.basename(fn)[6:-4])
    sysm = T.make_system(T._hen_spec(1), np.random.default_rng(1000 + rep))
    H, Y, Xt, sigma, St, pairs = Z["H"], Z["Y"], Z["Xt"], Z["sigma"], Z["Strue"], [tuple(p) for p in Z["pairs"]]
    loc = {k: Z[k] for k in ("mu", "var", "beta", "cdf", "pdf")}
    n, d = Y.shape; s2 = sigma ** 2
    floor = 1.0 / T.safe_eigh(np.cov(H.T), values_only=True).max()
    ident = V.identifiable(sysm, Y); idx = np.where(ident)[0]
    pooled, *_ = V.estimate_variances(loc, Y, sysm, s2, floor)
    Xr = []
    for t in range(n):
        r = Y[t] - loc["mu"][t]; rho = np.clip(pooled / loc["var"][t], 1e-4, 1.0)
        Xr.append(T.tpfn_hybrid(Y[t], r, loc["var"][t], rho, sysm))
    Xr = np.array(Xr)
    corr = lambda S, i, j: S[i, j] / np.sqrt(abs(S[i, i] * S[j, j]))
    Sf, rank, npar = V.estimate_covariance(loc, Y, sysm, pooled, floor, Xr)
    true_pairs = set(pairs)
    others = [(i, j) for a, i in enumerate(idx) for j in idx[a + 1:] if (i, j) not in true_pairs]
    rng = np.random.default_rng(rep); ctrl = [others[k] for k in rng.choice(len(others), 2, replace=False)]
    Sr, rr, nr = V.estimate_covariance(loc, Y, sysm, pooled, floor, Xr, pairs=pairs + ctrl)
    return {"rep": rep, "pairs": pairs, "ctrl": ctrl,
            "var_abs": float(np.median(np.abs(np.log(pooled[ident] / s2[ident])))),
            "full_rank": rank, "full_npar": npar,
            "full_corr_true": [round(float(corr(Sf, i, j)), 3) for i, j in pairs],
            "full_corr_others_med": float(np.median([abs(corr(Sf, i, j)) for i, j in others])),
            "restr_corr_true": [round(float(corr(Sr, i, j)), 3) for i, j in pairs],
            "restr_corr_ctrl": [round(float(corr(Sr, i, j)), 3) for i, j in ctrl]}


def analyse_monitor(D):
    """Pooled local s.d. ratio sigma_hat / sigma_spec per window, degraded sensor and the others."""
    out = []
    for fn in sorted(glob.glob(f"{D}/mon_w*.npz"), key=lambda f: int(f.split("_w")[1][:-4])):
        Z = np.load(fn); te = int(Z["te"]); j = int(Z["jdeg"])
        sysm = T.make_system(T._hen_spec(1), np.random.default_rng(1000))
        H, Y, sigma = Z["H"], Z["Y"], Z["sigma"]
        loc = {k: Z[k] for k in ("mu", "var", "beta", "cdf", "pdf")}
        floor = 1.0 / T.safe_eigh(np.cov(H.T), values_only=True).max()
        ident = V.identifiable(sysm, Y)
        Ls = [T.precision(loc["var"][t], loc["beta"][t], floor)[0] for t in range(len(Y))]
        lv = np.array([T.noise_ratio_forward(Ls[t], sysm.J(Y[t]), loc["var"][t]) * loc["var"][t] for t in range(len(Y))])
        ratio = np.sqrt(np.median(lv, 0) / sigma ** 2)
        frac = max(0, min(250, te - 300 + 0)) / 250 if te > 300 else 0.0
        out.append({"te": te, "jdeg": j, "ratio_deg": float(ratio[j]),
                    "ratio_deg_expected": float(np.sqrt((1 - frac) + 9 * frac)),
                    "ratio_others_med": float(np.median(ratio[ident & (np.arange(len(sigma)) != j)])),
                    "ratio_others_max": float(np.max(ratio[ident & (np.arange(len(sigma)) != j)])),
                    "local_deg": (np.sqrt(lv[:, j] / sigma[j] ** 2)).tolist()})
    return out
