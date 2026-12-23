"""Correlated measurement errors on the heat-exchanger network (m = 1): two pairs of
sensors with error correlation 0.6 (common transmitter / reference).  Same history
states as the main runs; errors drawn from the full covariance.  Writes corr_r<rep>.npz."""
import sys, os, time, numpy as np
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src")]
import tabpfn_dr as T, variance_study as V
from tabpfn import TabPFNRegressor
CK, OUT = os.environ["CK"], os.environ["OUT"]
def _make(self):
    return TabPFNRegressor(n_estimators=self.cfg.n_estimators, device="cpu", random_state=self.seed, model_path=CK)
T.TabPFNBackend._make = _make
cfg = T.Config(device="cpu"); NT = int(os.environ.get("NT", 60)); RHO = 0.6
for rep in range(int(os.environ.get("REPS", 3))):
    fn = f"{OUT}/corr_r{rep}.npz"
    if os.path.exists(fn): continue
    spec = T._hen_spec(1)
    sysm = T.make_system(spec, np.random.default_rng(1000 + rep))
    rng = np.random.default_rng(9100 + rep)
    X = sysm.sample_states(500 + NT, rng, "flowsheet")
    sigma = sysm.sigma.copy()
    ident = np.where(V.identifiable(sysm, X))[0]
    pairs = [(int(ident[0]), int(ident[1])), (int(ident[-2]), int(ident[-1]))]
    S = np.diag(sigma ** 2)
    for i, j in pairs:
        S[i, j] = S[j, i] = RHO * sigma[i] * sigma[j]
    E = rng.multivariate_normal(np.zeros(len(sigma)), S, size=len(X))
    Yall = X + E; H, Y, Xt = Yall[:500], Yall[500:], X[500:]
    t0 = time.time(); loc = T.extract_local(H, Y, cfg, 7000 + rep, slopes=True)
    np.savez(fn, H=H, Y=Y, Xt=Xt, sigma=sigma, Strue=S, pairs=np.array(pairs),
             **{k: loc[k] for k in ("mu", "var", "beta", "cdf", "pdf")})
    print("corr", rep, pairs, round(time.time() - t0, 1), flush=True)
print("done corr", flush=True)
