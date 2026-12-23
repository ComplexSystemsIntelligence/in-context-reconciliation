"""Monitoring with a moving context window (heat-exchanger network, m = 1).
A stream of 600 measurements; the error s.d. of one redundant sensor triples from t = 300.
For each window end t_e in 250, 300, ..., 550 the network receives the last 250 measurements
as context and is queried at the next 30 measurements; the local variances are pooled per window."""
import sys, os, time, numpy as np
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src")]
import tabpfn_dr as T, variance_study as V
from tabpfn import TabPFNRegressor
CK, OUT = os.environ["CK"], os.environ["OUT"]
def _make(self):
    return TabPFNRegressor(n_estimators=self.cfg.n_estimators, device="cpu", random_state=self.seed, model_path=CK)
T.TabPFNBackend._make = _make
cfg = T.Config(device="cpu")
spec = T._hen_spec(1); sysm = T.make_system(spec, np.random.default_rng(1000))
rng = np.random.default_rng(424242)
X = sysm.sample_states(600, rng, "flowsheet"); sigma = sysm.sigma.copy()
ident = np.where(V.identifiable(sysm, X))[0]; jdeg = int(ident[len(ident) // 2])
sd = np.tile(sigma, (600, 1)); sd[300:, jdeg] *= 3.0
Y = X + rng.normal(0, 1, X.shape) * sd
W, Q = 250, 30
for te in range(250, 600, 50):
    fn = f"{OUT}/mon_w{te}.npz"
    if os.path.exists(fn) or te + Q > 600: continue
    H, Yq, Xq = Y[te - W:te], Y[te:te + Q], X[te:te + Q]
    t0 = time.time(); loc = T.extract_local(H, Yq, cfg, 8000 + te, slopes=True)
    np.savez(fn, H=H, Y=Yq, Xt=Xq, sigma=sigma, sd=sd[te:te + Q], jdeg=jdeg, te=te,
             **{k: loc[k] for k in ("mu", "var", "beta", "cdf", "pdf")})
    print("mon", te, jdeg, round(time.time() - t0, 1), flush=True)
print("done mon", flush=True)
