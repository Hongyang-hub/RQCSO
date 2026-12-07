"""RQCSO and its variants on the 12 instances of the positive-screen rule problem.

    python experiments/fetch_nlst.py                                     # once: NLST tables from the IDC
    python experiments/run_rules.py --algos RQCSO,CSO --seeds 30 --n-proc 8 --out results/rules
Budget 5,000 evaluations; population 50 except the adaptive DE variants (own initial size) and MCSO (48);
seeds 2026 + 829 i. One .npz file per run with the best rule and its
false-positive rate and sensitivity on the development and on the other network.
"""
from __future__ import annotations

import argparse
import os
import time
from multiprocessing import Pool

import numpy as np

from algorithms import ALGORITHMS, SHADE
from rule_problem import RuleProblem, INSTANCES, instance_name, describe

MAX_FES = 5000
CHECKPOINTS = (1000, 2000, 3000, 4000, 5000)


def run_one(args):
    algo, (net, delta, outcome), seed, out = args
    name = instance_name(net, delta, outcome)
    path = os.path.join(out, name, f"{algo}_seed{seed}.npz")
    if os.path.exists(path):
        return "skip"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    p = RuleProblem(net, delta, outcome)
    t0 = time.time()
    kw = {"seed": seed}
    if not algo.startswith(SHADE):
        kw["pop_size"] = 48 if algo == "MCSO" else 50
    r = ALGORITHMS[algo](p, max_fes=MAX_FES, **kw)
    hf, hb = np.array(r.history_fes, float), np.array(r.history_best_f, float)
    at = [float(hb[hf <= c].min()) if (hf <= c).any() else np.nan for c in CHECKPOINTS]
    info = describe(r.best_x, net, delta, outcome)
    np.savez(path, algo=algo, instance=name, seed=seed, best_f=r.best_f, best_x=r.best_x, n_evals=p.n_evals,
             elapsed=time.time() - t0, checkpoints=np.array(CHECKPOINTS), best_at=np.array(at),
             **{k: v for k, v in info.items()})
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algos", required=True)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--n-proc", type=int, default=1)
    ap.add_argument("--out", default="results/rules")
    a = ap.parse_args()
    tasks = [(al, inst, 2026 + 829 * i, a.out) for al in a.algos.split(",") for inst in INSTANCES for i in range(a.seeds)]
    with Pool(a.n_proc) as pool:
        res = pool.map(run_one, tasks, chunksize=1)
    print(f"{len(tasks)} tasks: {res.count('ok')} run, {res.count('skip')} skipped")


if __name__ == "__main__":
    main()
