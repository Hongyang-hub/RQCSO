"""GA, DE and PSO from mealpy 3.0.3, run under the same evaluation budget as the other algorithms.

mealpy checks its own termination only between generations, so it could overshoot max_fes by up to one population.
Here the objective raises once max_fes evaluations have been made and the best solution is the best of exactly
max_fes evaluations, as for every other algorithm. mealpy's own termination is set out of reach.

Parameters (population 100 unless set by the caller):
  GA   BaseGA: pc = 0.95, pm = 0.025, tournament selection (k_way = 0.2), uniform crossover, flip mutation (defaults)
  DE   OriginalDE, strategy 0 (DE/rand/1/bin): F = 0.5, CR = 0.9
  PSO  OriginalPSO: w = 0.729, c1 = c2 = 1.49445
"""
from __future__ import annotations

import numpy as np

from rqcso.common import RunResult


class _Stop(Exception):
    pass


def _run(problem, max_fes, seed, model, name):
    from mealpy import FloatVar
    best = {"f": np.inf, "x": None}
    hist_fes, hist_f = [], []

    def obj(x):
        if problem.n_evals >= max_fes:
            raise _Stop
        f = problem.evaluate(x)
        if f < best["f"]:
            best["f"], best["x"] = f, np.array(x, copy=True)
        if problem.n_evals % 100 == 0 or problem.n_evals == max_fes:
            hist_fes.append(problem.n_evals); hist_f.append(best["f"])
        return f

    prob = {"bounds": FloatVar(lb=problem.lb.tolist(), ub=problem.ub.tolist()), "minmax": "min", "obj_func": obj,
            "log_to": None}
    try:
        model.solve(prob, termination={"max_fe": 100 * max_fes, "max_epoch": 100000}, seed=int(seed) % (2 ** 32))
    except _Stop:
        pass
    return RunResult(best_f=best["f"], best_x=best["x"], history_fes=hist_fes, history_best_f=hist_f,
                     algo=name, problem_name=getattr(problem, "name", ""), seed=seed)


def ga(problem, max_fes, pop_size=100, seed=0):
    from mealpy.evolutionary_based.GA import BaseGA
    return _run(problem, max_fes, seed, BaseGA(epoch=100000, pop_size=pop_size, pc=0.95, pm=0.025), "GA")


def de(problem, max_fes, pop_size=100, seed=0):
    from mealpy.evolutionary_based.DE import OriginalDE
    return _run(problem, max_fes, seed, OriginalDE(epoch=100000, pop_size=pop_size, wf=0.5, cr=0.9, strategy=0), "DE")


def pso(problem, max_fes, pop_size=100, seed=0):
    from mealpy.swarm_based.PSO import OriginalPSO
    return _run(problem, max_fes, seed, OriginalPSO(epoch=100000, pop_size=pop_size, c1=1.49445, c2=1.49445, w=0.729), "PSO")
