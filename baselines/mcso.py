"""MCSO: modified competitive swarm optimizer with tri-competition.

Mohapatra, P., Das, K. N., & Roy, S. (2017). A modified competitive swarm optimizer for large scale optimization
problems. Applied Soft Computing, 59, 340-362. Implemented from Section 3 (Eqs. 1-4, Algorithm 1, Fig. 1).

Every generation the swarm is split at random into triplets. In each triplet the best particle (winner) passes
unchanged; the second (loser1) and the third (loser2) learn from the winner:
    v_l1 = R1 v_l1 + R2 (x_w - x_l1) + phi1 R3 (x_mean - x_l1),   x_l1 = x_l1 + v_l1          (Eqs. 1-2)
    v_l2 = R4 v_l2 + R5 (x_w - x_l2) + phi2 R6 (x_mean - x_l2),   x_l2 = x_l2 + v_l2          (Eqs. 3-4)
so two thirds of the swarm are evaluated per generation. phi1 = 0.1, phi2 = 0.2: the overall recommendation of
the original article for CEC2013. The swarm size must be a multiple of three (99 for the population of 100 used elsewhere).
Not fully specified in the original article and chosen here: x_mean is the mean position of the whole swarm at the start of the
generation, as in CSO; positions outside the bounds are reflected as in the CSO implementation of this project.
"""
from __future__ import annotations

import numpy as np

from rqcso.common import RunResult, make_rng, mirror_bound

DEFAULT_POP_SIZE = 99
PHI1, PHI2 = 0.1, 0.2


def optimize(problem, max_fes: int, pop_size: int = DEFAULT_POP_SIZE, seed: int = 0,
             phi1: float = PHI1, phi2: float = PHI2) -> RunResult:
    rng = make_rng(seed)
    dim, lb, ub = problem.dim, problem.lb, problem.ub
    m = pop_size - pop_size % 3 if pop_size % 3 else pop_size
    X = lb + rng.random((m, dim)) * (ub - lb)
    V = np.zeros((m, dim))
    F = np.array([problem.evaluate(X[i]) for i in range(m)])
    bi = int(np.argmin(F)); best_f, best_x = F[bi], X[bi].copy()
    hist_fes, hist_f = [problem.n_evals], [best_f]

    stop = False
    while problem.n_evals < max_fes and not stop:
        order = rng.permutation(m)
        Xmean = X.mean(axis=0)
        for k in range(m // 3):
            tri = order[3 * k:3 * k + 3]
            w, l1, l2 = tri[np.argsort(F[tri], kind="stable")]
            for l, phi in ((l1, phi1), (l2, phi2)):
                r1, r2, r3 = rng.random(dim), rng.random(dim), rng.random(dim)
                V[l] = r1 * V[l] + r2 * (X[w] - X[l]) + phi * r3 * (Xmean - X[l])
                X[l] = mirror_bound(X[l] + V[l], lb, ub)
                F[l] = problem.evaluate(X[l])
                if F[l] < best_f:
                    best_f, best_x = F[l], X[l].copy()
                if problem.n_evals >= max_fes:
                    stop = True
                    break
            if stop:
                break
        hist_fes.append(problem.n_evals); hist_f.append(best_f)

    return RunResult(best_f=best_f, best_x=best_x, history_fes=hist_fes, history_best_f=hist_f,
                     algo="MCSO", problem_name=getattr(problem, "name", ""), seed=seed)
