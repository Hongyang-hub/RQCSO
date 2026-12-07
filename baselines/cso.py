"""Original Competitive Swarm Optimizer (CSO).

Cheng, R., & Jin, Y. (2015). A competitive swarm optimizer for large scale
optimization. IEEE Transactions on Cybernetics, 45(2), 191-204.

Each generation: pairwise random competitions decide winner/loser; the
winner is passed unchanged into the next generation, the loser updates by
learning from the winner and the swarm mean (Eqs. 6-7 of the original article). No
gbest/pbest memory is used anywhere, by design.
"""
from __future__ import annotations

import numpy as np

from rqcso.common import RunResult, make_rng, mirror_bound

DEFAULT_POP_SIZE = 100
DEFAULT_PHI = 0.1


def optimize(problem, max_fes: int, pop_size: int = DEFAULT_POP_SIZE, seed: int = 0, phi: float = DEFAULT_PHI) -> RunResult:
    rng = make_rng(seed)
    dim = problem.dim
    lb, ub = problem.lb, problem.ub
    if pop_size % 2 != 0:
        pop_size += 1

    X = lb + rng.random((pop_size, dim)) * (ub - lb)
    V = np.zeros((pop_size, dim))
    F = np.array([problem.evaluate(X[i]) for i in range(pop_size)])

    best_idx = int(np.argmin(F))
    best_f = F[best_idx]
    best_x = X[best_idx].copy()

    history_fes = [problem.n_evals]
    history_best_f = [best_f]

    while problem.n_evals < max_fes:
        order = rng.permutation(pop_size)
        Xmean = X.mean(axis=0)
        for k in range(pop_size // 2):
            i, j = order[2 * k], order[2 * k + 1]
            if F[i] <= F[j]:
                w, l = i, j
            else:
                w, l = j, i
            r1 = rng.random(dim)
            r2 = rng.random(dim)
            r3 = rng.random(dim)
            V[l] = r1 * V[l] + r2 * (X[w] - X[l]) + phi * r3 * (Xmean - X[l])
            X[l] = mirror_bound(X[l] + V[l], lb, ub)
            F[l] = problem.evaluate(X[l])
            if F[l] < best_f:
                best_f = F[l]
                best_x = X[l].copy()
            if problem.n_evals >= max_fes:
                break

        history_fes.append(problem.n_evals)
        history_best_f.append(best_f)

    return RunResult(best_f=best_f, best_x=best_x, history_fes=history_fes, history_best_f=history_best_f,
                      algo="CSO", problem_name=getattr(problem, "name", ""), seed=seed)
