"""Rebuilds every table, figure and chart from the stored runs (no GPU needed).

    python reproduce.py            tables, figures and the data of the results page
    python reproduce.py --fresh    additionally computes missing TabPFN runs
                                   (needs `pip install -e .[tabpfn]`; hours on a GPU)
"""
import argparse
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
import build_site

import extended_tables
import runstore
import tabpfn_dr as T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fresh", action="store_true", help="compute the TabPFN runs instead of reading the stored ones")
    ap.add_argument("--runs", help="folder for the individual runs (default: temporary)")
    a = ap.parse_args()
    runs = Path(a.runs) if a.runs else Path(tempfile.mkdtemp(prefix="runs_"))
    models = [m for m in runstore.MODELS if not (a.fresh and m == "tabpfn")]
    print(f"{runstore.unpack(runs, models)} stored runs unpacked to {runs}")
    cfg = T.Config(run_dir=str(runs), out_dir=str(ROOT / "results"), fig_dir=str(ROOT / "figures"))
    if a.fresh:
        T.run_all(cfg)
    T.write_outputs(cfg)
    T.write_model_outputs(cfg)
    extended_tables.write(ROOT / "results")
    build_site.main()
    print("done: results/, figures/ and docs/data.js are up to date")


if __name__ == "__main__":
    main()
