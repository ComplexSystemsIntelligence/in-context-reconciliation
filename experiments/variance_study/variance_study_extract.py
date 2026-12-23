"""Extraction driver for the variance study (local CPU, TabPFN v2 weights via model_path).
Writes the local conditionals (mu, var, beta, cdf, pdf) of each run to OUT/<tag>_r<rep>.npz."""
import sys, os, time, numpy as np
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src")]
import tabpfn_dr as T, variance_study as V
from tabpfn import TabPFNRegressor
CK, OUT = os.environ["CK"], os.environ["OUT"]
def _make(self):
    return TabPFNRegressor(n_estimators=self.cfg.n_estimators, device="cpu", random_state=self.seed, model_path=CK)
T.TabPFNBackend._make = _make
cfg = T.Config(device="cpu")
NT, REPS = int(os.environ.get("NT", 60)), int(os.environ.get("REPS", 5))
CONFIGS = {"hen_m1": T._hen_spec(1), "hen_m3": T._hen_spec(3),
           "e2_gauss": {"gen": "flowsheet", "S": 16, "noise": "gauss"},
           "e2_contam": {"gen": "flowsheet", "S": 16, "noise": "contam"}}
def save(fn, H, Y, Xt, sigma, Vt, loc, seed):
    np.savez(fn, H=H, Y=Y, Xt=Xt, sigma=sigma, Vt=Vt, seed=seed,
             **{k: loc[k] for k in ("mu", "var", "beta", "cdf", "pdf")})
for rep in range(REPS):
    for tag, spec in CONFIGS.items():
        fn = f"{OUT}/{tag}_r{rep}.npz"
        if os.path.exists(fn): continue
        sysm, H, Xt, Y, sigma, Vt, seed = V.data_like_one_run(spec, cfg, rep)
        t0 = time.time()
        loc = T.extract_local(H, Y[:NT], cfg, seed, slopes=True)
        save(fn, H, Y[:NT], Xt[:NT], sigma, Vt[:NT], loc, seed)
        print(tag, rep, round(time.time() - t0, 1), flush=True)
# monitoring stream: HEN m=1, rep 0 history; 240 new measurements, sensor JDEG's sigma x3 from t=120
fn = f"{OUT}/monitor.npz"
if not os.path.exists(fn):
    spec = T._hen_spec(1)
    sysm, H, _, _, sigma, _, seed = V.data_like_one_run(spec, cfg, 0)
    rng = np.random.default_rng(424242)
    Xs = sysm.sample_states(240, rng, "flowsheet")
    ident = V.identifiable(sysm, Xs)
    jdeg = int(np.where(ident)[0][-1])
    sd = np.tile(sigma, (240, 1)); sd[120:, jdeg] *= 3.0
    Ys = Xs + rng.normal(0, 1, Xs.shape) * sd
    t0 = time.time()
    loc = T.extract_local(H, Ys, cfg, seed, slopes=True)
    save(fn, H, Ys, Xs, sigma, sd ** 2, loc, seed)
    np.save(f"{OUT}/monitor_jdeg.npy", np.array([jdeg]))
    print("monitor", jdeg, round(time.time() - t0, 1), flush=True)
print("done", flush=True)
