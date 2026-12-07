"""Collect the per-run .npz files of run_cec.py and run_rules.py into the two run-level tables.

    python experiments/collect.py --cec runs/cec --rules runs/rules --out results

writes results/cec_runs.csv and results/rule_runs.csv, the input of the scripts in analysis/. Either option may be
omitted. The study of a run is derived from the algorithm name:
    *-rho<value>  sensitivity         (RQCSO with another value of rho)
    *-start<...>, *-random, *-best    ablation
    otherwise     comparison
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd

RULE_COLUMNS = ["dev_fpr", "dev_sens", "feasible", "length", "test_fpr", "test_sens", "test_ref_fpr", "test_ref_sens"]


def study_of(algo: str) -> str:
    if "-rho" in algo:
        return "sensitivity"
    if "-start" in algo or algo.endswith("-random") or algo.endswith("-best"):
        return "ablation"
    return "comparison"


def scalar(z, key):
    v = z[key]
    return v.item() if v.ndim == 0 else v


def collect_cec(root: str) -> pd.DataFrame:
    rows = []
    for path in sorted(glob.glob(os.path.join(root, "*", "D*", "F*", "*.npz"))):
        z = np.load(path)
        algo = str(scalar(z, "algo"))
        rows.append({"study": study_of(algo), "algorithm": algo, "suite": str(scalar(z, "suite")),
                     "dim": int(scalar(z, "dim")), "function": int(scalar(z, "func")), "seed": int(scalar(z, "seed")),
                     "best_f": float(scalar(z, "best_f"))})
    return pd.DataFrame(rows).sort_values(["study", "algorithm", "suite", "dim", "function", "seed"], kind="stable")


def collect_rules(root: str) -> pd.DataFrame:
    rows = []
    for path in sorted(glob.glob(os.path.join(root, "*", "*.npz"))):
        z = np.load(path)
        algo = str(scalar(z, "algo"))
        row = {"study": study_of(algo), "algorithm": algo, "instance": str(scalar(z, "instance")),
               "seed": int(scalar(z, "seed")), "best_f": float(scalar(z, "best_f"))}
        for k in RULE_COLUMNS:
            v = scalar(z, k)
            row[k] = bool(v) if k == "feasible" else (int(v) if k == "length" else float(v))
        for c, b in zip(z["checkpoints"], z["best_at"]):
            row[f"best_f_at_{int(c)}"] = float(b)
        row["rule"] = str(scalar(z, "rule"))
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["study", "algorithm", "instance", "seed"], kind="stable")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cec", help="Output root of run_cec.py.")
    ap.add_argument("--rules", help="Output root of run_rules.py.")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    if not a.cec and not a.rules:
        ap.error("Give --cec, --rules or both.")
    os.makedirs(a.out, exist_ok=True)
    for root, fn, name in ((a.cec, collect_cec, "cec_runs.csv"), (a.rules, collect_rules, "rule_runs.csv")):
        if root:
            df = fn(root)
            if df.empty:
                raise SystemExit(f"No .npz files found under {root}")
            df.to_csv(os.path.join(a.out, name), index=False)
            print(f"{name}: {len(df)} runs")


if __name__ == "__main__":
    main()
