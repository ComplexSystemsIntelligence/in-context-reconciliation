"""Two-sensor heater used by the interactive figure of the results page.

A pretrained network receives 300 noisy readings of the flow and the outlet
temperature and returns the conditional median and scale of each sensor given
the other, on a grid. No parameter is fitted.

Usage: python experiments/heater_demo.py --weights <folder>
"""
import argparse
import json
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    a = ap.parse_args()
    from epicl import EpICLRegressor

    rng = np.random.default_rng(7)
    noise = np.array([0.04, 0.8])
    flow = rng.normal(2.0, 0.35, 400)
    flow = flow[(flow > 1.2) & (flow < 2.9)][:300]
    X = np.c_[flow, 20 + 60 / flow]                     # heater with constant duty
    H = X + rng.normal(size=X.shape) * noise
    grids = {"T": (0, 1, np.linspace(1.05, 3.0, 79)), "F": (1, 0, np.linspace(38, 72, 69))}
    out = {}
    for name, (given, target, g) in grids.items():
        net = EpICLRegressor(size="small", n_estimators=4, kv_cache=True, weights=a.weights,
                             device="cpu", random_state=1).fit(H[:, [given]], H[:, target])
        q = net.predict_quantiles(g[:, None], [0.1587, 0.5, 0.8413])
        out[name] = {"g": g.round(4).tolist(), "nu": q[:, 1].round(4).tolist(),
                     "s": ((q[:, 2] - q[:, 0]) / 2).round(4).tolist()}
    out["H"] = H.round(3).tolist()
    path = Path(__file__).resolve().parents[1] / "data" / "heater_demo.json"
    path.write_text(json.dumps(out))
