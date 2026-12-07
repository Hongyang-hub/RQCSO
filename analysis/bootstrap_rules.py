"""Sampling uncertainty of the rules selected from the runs of RQCSO.

For each of the 12 instances, the rule of the RQCSO run with the median objective, selected as the example rule of
analysis/data_and_example.py, is evaluated on the development network and on the other network: TP, FN, FP and TN
counts for the rule and for Lung-RADS v2022, and participant-cluster bootstrap 95% intervals (B = 2000; participants resampled with
replacement, all screens of a participant kept together) of the differences in sensitivity and false-positive rate,
rule minus Lung-RADS v2022, computed on the same resample.

    python analysis/bootstrap_rules.py   ->  tables/bootstrap_rules.json and a printed table
Needs the NLST tables (python experiments/fetch_nlst.py) and results/rule_runs.csv.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from nlst_soo.data import load                              # noqa: E402
from nlst_soo.rules import Evaluator, load_rule             # noqa: E402

RUNS = pd.read_csv(os.path.join(ROOT, "results", "rule_runs.csv"), float_precision="round_trip")
INST = [(n, d, o) for n in ("LSS", "ACRIN") for d in (0, 1, 2) for o in ("all", "significant")]
B = 2000
V2022 = load_rule(os.path.join(ROOT, "rules", "comparators", "lungrads_v2022.json"))


def median_rule(net, d, o):
    g = RUNS[(RUNS.study == "comparison") & (RUNS.algorithm == "RQCSO") & (RUNS.instance == f"{net}_d{d}_{o}")]
    assert len(g) == 30
    g = g.sort_values("seed").sort_values("best_f", kind="stable")
    return json.loads(g.iloc[len(g) // 2].rule)


def counts(pos, case):
    return {"TP": int((pos & case).sum()), "FN": int((~pos & case).sum()), "FP": int((pos & ~case).sum()),
            "TN": int((~pos & ~case).sum())}


def main():
    ds = load()
    nets = {}
    for net in ("LSS", "ACRIN"):
        sub = ds.subset((ds.screens.network == net).to_numpy())
        ev = Evaluator(sub)
        pid = sub.screens["pid"].to_numpy()
        _, part = np.unique(pid, return_inverse=True)
        nets[net] = (ev, sub.screens["case"].to_numpy(), ~sub.screens["bac"].to_numpy(), part)
    rng = np.random.default_rng(2026)
    draws = {}
    for net, v in nets.items():
        m = v[3].max() + 1
        draws[net] = np.stack([np.bincount(rng.integers(0, m, m), minlength=m) for _ in range(B)]).astype(np.float32)
    out = []
    for net, d, o in INST:
        rule = median_rule(net, d, o)
        row = {"instance": f"{net}_d{d}_{o}", "rule": rule}
        for role, n2 in (("dev", net), ("other", "ACRIN" if net == "LSS" else "LSS")):
            ev, case, sig, part = nets[n2]
            keep = sig if o == "significant" else np.ones(len(case), bool)
            pr, pv = ev.screen_positive(rule)[keep], ev.screen_positive(V2022)[keep]
            c, pt = case[keep], part[keep]
            np_ = pt.max() + 1
            agg = {k: np.bincount(pt, w.astype(float), np_) for k, w in
                   (("tp_r", pr & c), ("tp_v", pv & c), ("cas", c), ("fp_r", pr & ~c), ("fp_v", pv & ~c), ("neg", ~c))}
            W = draws[n2][:, :np_]
            assert W.shape[1] == np_
            m = {k: W @ v.astype(np.float32) for k, v in agg.items()}
            ds_ = (m["tp_r"] - m["tp_v"]) / m["cas"]
            df_ = (m["fp_r"] - m["fp_v"]) / m["neg"]
            row[role] = {"network": n2, "rule": counts(pr, c), "v2022": counts(pv, c),
                         "d_sens": float(pr[c].mean() - pv[c].mean()), "d_fpr": float(pr[~c].mean() - pv[~c].mean()),
                         "d_sens_ci": [float(x) for x in np.percentile(ds_, [2.5, 97.5])],
                         "d_fpr_ci": [float(x) for x in np.percentile(df_, [2.5, 97.5])]}
        out.append(row)
    os.makedirs(os.path.join(ROOT, "tables"), exist_ok=True)
    with open(os.path.join(ROOT, "tables", "bootstrap_rules.json"), "w") as f:
        json.dump(out, f, indent=1)
    for r in out:
        for role in ("dev", "other"):
            x = r[role]
            print(f"{r['instance']:22s} {role:5s} {x['network']:5s} rule {x['rule']} v2022 {x['v2022']} "
                  f"dSens {100 * x['d_sens']:+.2f} [{100 * x['d_sens_ci'][0]:+.2f}, {100 * x['d_sens_ci'][1]:+.2f}] "
                  f"dFPR {100 * x['d_fpr']:+.2f} [{100 * x['d_fpr_ci'][0]:+.2f}, {100 * x['d_fpr_ci'][1]:+.2f}]")


if __name__ == "__main__":
    main()
