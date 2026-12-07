"""Run RQCSO and its variants on CEC2017 (D = 30, 50) and CEC2022 (D = 10, 20), 1000 x D evaluations, 30 runs.

    python experiments/run_cec.py --algo RQCSO --suite cec2022 --func 1 --dim 10 --run-index 0   # one run
    python experiments/run_cec.py --algo RQCSO --suite cec2017 --batch --n-proc 8                # all runs
Algorithms: see experiments/algorithms.py. Seeds: 2026 + 829 k for run k = 0, ..., 29. One .npz file per run.
"""
from __future__ import annotations

import argparse
import os
import time
from multiprocessing import Pool

import numpy as np

from cec_problems import make_cec2017_problem, make_cec2022_problem, CEC2017_FUNC_IDS, CEC2022_FUNC_IDS
from algorithms import ALGORITHMS

SEED_BASE = 2026
SEED_STRIDE = 829

SUITE_DIMS = {"cec2017": (30, 50), "cec2022": (10, 20)}
SUITE_FUNCS = {"cec2017": CEC2017_FUNC_IDS, "cec2022": CEC2022_FUNC_IDS}
N_SEEDS_DEFAULT = 30


def seed_for_run_index(run_index: int) -> int:
    return SEED_BASE + SEED_STRIDE * run_index


def make_problem(suite: str, func: int, dim: int):
    if suite == "cec2017":
        return make_cec2017_problem(func, dim)
    if suite == "cec2022":
        return make_cec2022_problem(func, dim)
    raise ValueError(f"Unknown suite: {suite}")


def result_path(out_dir: str, suite: str, dim: int, func: int, algo: str, seed: int) -> str:
    d = os.path.join(out_dir, suite, f"D{dim}", f"F{func}")
    os.makedirs(d, exist_ok=True)
    safe_algo = algo.replace("/", "_").replace("&", "and").replace("+", "plus")
    return os.path.join(d, f"{safe_algo}_seed{seed}.npz")


def run_single(algo: str, suite: str, func: int, dim: int, seed: int, max_fes: int | None,
               pop_size: int | None, out_dir: str, overwrite: bool = False) -> str:
    path = result_path(out_dir, suite, dim, func, algo, seed)
    if os.path.exists(path) and not overwrite:
        return path

    if algo not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm '{algo}'. Known: {sorted(ALGORITHMS)}")
    fn = ALGORITHMS[algo]

    problem = make_problem(suite, func, dim)
    fes_budget = max_fes if max_fes is not None else 1000 * dim

    kwargs = {"seed": seed}
    if pop_size is not None:
        kwargs["pop_size"] = pop_size

    t0 = time.time()
    result = fn(problem, max_fes=fes_budget, **kwargs)
    elapsed = time.time() - t0
    error = problem.error(result.best_f)

    np.savez(
        path,
        algo=algo, suite=suite, func=func, dim=dim, seed=seed,
        max_fes=fes_budget, n_evals=problem.n_evals,
        best_f=result.best_f, error=error, elapsed_sec=elapsed, n_challenge=result.n_challenge, n_accepted=result.n_accepted,
        history_fes=np.array(result.history_fes),
        history_best_f=np.array(result.history_best_f),
        best_x=result.best_x,
    )
    return path


def _run_single_star(args_tuple):
    algo, suite, func, dim, seed, max_fes, pop_size, out_dir, overwrite = args_tuple
    try:
        path = run_single(algo, suite, func, dim, seed, max_fes, pop_size, out_dir, overwrite)
        return ("OK", algo, suite, func, dim, seed, path)
    except Exception as e:  # noqa: BLE001
        return ("FAIL", algo, suite, func, dim, seed, f"{type(e).__name__}: {e}")


def build_grid(algos, suite, funcs, dims, n_seeds, max_fes, pop_size, out_dir, overwrite):
    seeds = [seed_for_run_index(i) for i in range(n_seeds)]
    tasks = []
    for algo in algos:
        for dim in dims:
            for func in funcs:
                for seed in seeds:
                    tasks.append((algo, suite, func, dim, seed, max_fes, pop_size, out_dir, overwrite))
    return tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--algo", type=str, default=None, help=f"One of: {sorted(ALGORITHMS)}")
    parser.add_argument("--all-algos", action="store_true", help="Run every registered algorithm.")
    parser.add_argument("--suite", type=str, required=True, choices=["cec2017", "cec2022"])
    parser.add_argument("--func", type=int, default=None, help="Function number (single-run mode).")
    parser.add_argument("--dim", type=int, default=None, help="Dimension (single-run mode).")
    parser.add_argument("--seed", type=int, default=None, help="Explicit seed (single-run mode).")
    parser.add_argument("--run-index", type=int, default=0,
                         help="Seed derived as SEED_BASE + SEED_STRIDE*run_index (single-run mode, ignored if --seed given).")
    parser.add_argument("--max-fes", type=int, default=None, help="Default: 1000 * dim.")
    parser.add_argument("--pop-size", type=int, default=None, help="Override an algorithm's own default population size.")
    parser.add_argument("--out", type=str, default="results", help="Output directory root.")
    parser.add_argument("--overwrite", action="store_true", help="Recompute and overwrite existing result files.")

    parser.add_argument("--batch", action="store_true",
                         help="Run all dimensions, functions and seeds of the suite for the given algorithm(s).")
    parser.add_argument("--n-seeds", type=int, default=N_SEEDS_DEFAULT, help="Batch mode: number of independent runs.")
    parser.add_argument("--n-proc", type=int, default=1, help="Batch mode: worker processes for multiprocessing.Pool.")

    args = parser.parse_args()

    if args.all_algos:
        algos = sorted(ALGORITHMS)
    elif args.algo:
        algos = [args.algo]
    else:
        parser.error("Provide --algo NAME or --all-algos.")

    if args.batch:
        dims = SUITE_DIMS[args.suite] if args.dim is None else (args.dim,)
        funcs = SUITE_FUNCS[args.suite] if args.func is None else (args.func,)
        tasks = build_grid(algos, args.suite, funcs, dims, args.n_seeds, args.max_fes, args.pop_size, args.out, args.overwrite)
        print(f"Batch: {len(tasks)} runs ({len(algos)} algos x {len(dims)} dims x {len(funcs)} funcs x {args.n_seeds} seeds)")

        t0 = time.time()
        if args.n_proc > 1:
            with Pool(args.n_proc) as pool:
                results = pool.map(_run_single_star, tasks)
        else:
            results = [_run_single_star(t) for t in tasks]

        n_ok = sum(1 for r in results if r[0] == "OK")
        n_fail = len(results) - n_ok
        print(f"Done in {time.time() - t0:.1f}s: {n_ok} OK, {n_fail} FAIL")
        for r in results:
            if r[0] == "FAIL":
                print("  FAIL:", r[1:])
        return

    # Single-run mode
    if args.func is None or args.dim is None:
        parser.error("Single-run mode requires --func and --dim (or use --batch).")
    seed = args.seed if args.seed is not None else seed_for_run_index(args.run_index)
    for algo in algos:
        path = run_single(algo, args.suite, args.func, args.dim, seed, args.max_fes, args.pop_size, args.out, args.overwrite)
        print(f"{algo}: wrote {path}")


if __name__ == "__main__":
    main()
