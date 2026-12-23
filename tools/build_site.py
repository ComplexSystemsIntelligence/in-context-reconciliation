"""Writes docs/data.js and the downloadable CSV files from the stored runs."""
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import extended_tables as X
from runstore import read

RANGE = (1, 2, 3)


def hen(net, m, known="all", ge=0):
    return [r for r in read(f"runs_{net}")
            if r["spec"].get("gen") == "hen" and r["spec"]["noise"] == "gauss"
            and r["spec"].get("hrange", 1) == m and r["spec"].get("known", "all") == known
            and r["spec"].get("ge", 0) == ge and "n_hist" not in r["spec"]]


def mq(v):
    return [round(float(x), 4) for x in np.percentile(v, [50, 25, 75])]


def main():
    N = X.nonlinear()
    recon = {}
    for case, _ in X.CASES:
        known = "all" if case == "all" else "mass"
        classic = "IPCA/ERR" if case == "none" else "WLS-AM/ERR"
        recon[case] = [{"Classical": mq([r[classic] for r in hen("tabpfn", m, known)]),
                        **{k: mq(v) for k, v in N[case, m].items()}} for m in RANGE]
    tests = {"Balance-based test": "MT-oracle", "Linear fit": "Tail-GLG", "TabPFN": "Tail-TPFN"}
    faults = {}
    for lab, k in tests.items():
        faults[lab] = [{q: mq([r[f"{k}/{key}"] for r in hen("tabpfn", m, ge=10)])[0]
                        for q, key in (("alarm", "FA"), ("nonred", "POWER_nonred"), ("red", "LOC_red"))}
                       for m in RANGE]
    joint = [{"case": label, "m": m, "conditionals": round(float(np.median(c)), 4),
              "joint": round(float(np.median(j)), 4), "linear": round(float(np.median(a)), 4),
              "diff": [round(float(x), 4) for x in X.mean_ci(c - j)], "n": len(c)}
             for case, label in X.CASES for m in (2, 3) for a, c, j in [X.joint()[case, m]]]
    demo = json.loads((ROOT / "data" / "heater_demo.json").read_text())
    docs = ROOT / "docs"
    (docs / "data.js").write_text("window.DATA=" + json.dumps(
        {"recon": recon, "faults": faults, "joint": joint, "demo": demo}, separators=(",", ":")) + ";\n")
    with open(ROOT / "results" / "reconciliation.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["known_balances", "range_factor", "method", "median", "q25", "q75"])
        for case, label in X.CASES:
            for m, row in zip(RANGE, recon[case]):
                for k, v in row.items():
                    w.writerow([label, m, k, *v])
    with open(ROOT / "results" / "gross_errors.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["test", "range_factor", "false_alarm_rate", "detection_without_redundancy", "localization_with_redundancy"])
        for k, rows in faults.items():
            for m, r in zip(RANGE, rows):
                w.writerow([k, m, r["alarm"], r["nonred"], r["red"]])
    (docs / "csv").mkdir(exist_ok=True)
    for n in ("reconciliation", "gross_errors", "nonlinear", "joint_law"):
        shutil.copy(ROOT / "results" / f"{n}.csv", docs / "csv" / f"{n}.csv")


if __name__ == "__main__":
    main()
