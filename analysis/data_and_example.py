"""Screens of the two NLST networks and an example rule found by RQCSO.

Data: participants, screens and nodules per network, and Lung-RADS v2022 at category 3 or higher on them.
Example rule: the run of RQCSO with the median objective on LSS, Delta = 1 percentage point, all cancers.

    python analysis/data_and_example.py   ->  tables/data_summary.json, tables/example_rule.json
Needs the NLST tables (python experiments/fetch_nlst.py).
"""
import json
import os
import sys

import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from nlst_soo.problem import Problem, dataset   # noqa: E402

OUT = os.path.join(ROOT, "tables")


def main():
    os.makedirs(OUT, exist_ok=True)
    ds = dataset()
    S = ds.screens
    data = {}
    for net in ("LSS", "ACRIN"):
        sub = ds.subset((S.network == net).to_numpy())
        s, n = sub.screens, sub.nodules
        ref_all = Problem(ds, net, 0.0, "all").ref
        ref_sig = Problem(ds, net, 0.0, "significant").ref
        data[net] = {
            "participants": int(s.pid.nunique()),
            "screens": len(s),
            "baseline_screens": int((s.k == 0).sum()),
            "screens_with_measured_nodule": int((s.n_nodules > 0).sum()),
            "measured_nodules": len(n),
            "fixed_positives_without_measured_nodule": int(s.x4.sum()),
            "cancer_screens_all": int(s.case.sum()),
            "cancer_screens_significant": int((s.case & ~s.bac).sum()),
            "v2022_fpr_percent": round(100 * float(ref_all[1]), 3),
            "v2022_sensitivity_all_percent": round(100 * float(ref_all[0]), 3),
            "v2022_sensitivity_significant_percent": round(100 * float(ref_sig[0]), 3),
        }
    with open(os.path.join(OUT, "data_summary.json"), "w") as f:
        json.dump(data, f, indent=1)

    runs = pd.read_csv(os.path.join(ROOT, "results", "rule_runs.csv"), float_precision="round_trip")
    r = runs[(runs.study == "comparison") & (runs.algorithm == "RQCSO") & (runs.instance == "LSS_d1_all")]
    r = r.sort_values("seed").sort_values("best_f", kind="stable").reset_index(drop=True)
    ex = r.iloc[len(r) // 2]
    example = {"seed": int(ex.seed), "dev_fpr_percent": round(100 * ex.dev_fpr, 3),
               "dev_sensitivity_percent": round(100 * ex.dev_sens, 3), "rule": json.loads(ex.rule)}
    with open(os.path.join(OUT, "example_rule.json"), "w") as f:
        json.dump(example, f, indent=1)
    print(json.dumps({"data": data, "example_rule": example}, indent=1))


if __name__ == "__main__":
    main()
