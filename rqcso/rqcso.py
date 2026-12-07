"""RQCSO: Red Queen Competitive Swarm Optimizer.

RQCSO keeps the update loop of the competitive swarm optimizer (CSO; Cheng & Jin, 2015): in every generation the swarm
is split into random pairs, the winner of each pair passes unchanged, and the loser learns from the winner and the
swarm mean,
    v_l <- r1 o v_l + r2 o (x_w - x_l) + phi r3 o (x_mean - x_l),   x_l <- x_l + v_l.
It adds one mechanism inspired by the Red Queen hypothesis (Van Valen, 1973), the escalating rival test: in the second
half of the run, winners must keep proving themselves.

Escalating rival test. Once half of the evaluation budget T_max has been used, q(t) winners are challenged in every
generation, with q growing linearly from 0 at t = T_max/2 to 2 ceil(rho N/2) at t = T_max (at most all N/2 winners).
The challenged winners are those with the smallest scores m / (1 + s), where m = (f_loser - f_winner) / (f_max - f_min)
is the normalised margin of the pair at the start of the generation and s the winner's number of consecutive wins:
narrow and long-standing winners are challenged first. A challenged winner x_w generates
    u = x_w + r o (x_best - x_w) + beta (x_a - x_b),   r ~ U(0,1)^D, beta ~ U(0,1),
with x_best the best particle and x_a, x_b two other random particles (without the first term when x_w is the best);
u replaces x_w only if it is better, in which case s grows by one, otherwise s is reset to zero. Each challenge costs one
evaluation. rho is the only parameter added to CSO.

Bounds are handled by reflection. With rho = 0 the algorithm is CSO. Default parameters: N = 100, phi = 0.1,
rho = 0.7.
"""
from __future__ import annotations

import math

import numpy as np

from .common import RunResult, make_rng, mirror_bound

DEFAULT_POP_SIZE = 100
DEFAULT_PHI = 0.1
DEFAULT_RHO = 0.7


def _two_others(n, exclude, rng):
    a, b = rng.choice(n - 1, 2, replace=False)
    return a + (a >= exclude), b + (b >= exclude)


def optimize(problem, max_fes: int, pop_size: int = DEFAULT_POP_SIZE, seed: int = 0, phi: float = DEFAULT_PHI,
             rho: float = DEFAULT_RHO, t_start: float = 0.5, pick: str = "narrow") -> RunResult:
    """t_start and pick exist for the ablation study only (start of the test; 'narrow', 'random' or 'best' winners)."""
    rng = make_rng(seed)
    dim, lb, ub = problem.dim, problem.lb, problem.ub
    N = pop_size + (pop_size % 2)
    q_max = int(math.ceil(rho * N / 2))

    X = lb + rng.random((N, dim)) * (ub - lb)
    V = np.zeros((N, dim))
    F = np.array([problem.evaluate(X[i]) for i in range(N)])
    streak = np.zeros(N, dtype=np.int64)
    stats = {"challenges": 0, "accepted": 0}
    bi = int(np.argmin(F)); best_f, best_x = F[bi], X[bi].copy()
    hist_fes, hist_f = [problem.n_evals], [best_f]

    def consider(i):
        nonlocal best_f, best_x
        if F[i] < best_f:
            best_f, best_x = F[i], X[i].copy()

    while problem.n_evals < max_fes:
        order = rng.permutation(N)
        Xmean = X.mean(axis=0)
        g_best = int(np.argmin(F))
        spread = F.max() - F.min()
        pairs = []
        for k in range(N // 2):
            i, j = order[2 * k], order[2 * k + 1]
            pairs.append((i, j) if F[i] <= F[j] else (j, i))
        winners = np.array([w for w, _ in pairs])

        frac = problem.n_evals / max_fes
        q = int(math.ceil(2 * q_max * (frac - t_start) / (1 - t_start))) if frac > t_start else 0
        challenged = set()
        if q > 0:
            if pick == "random":
                challenged = set(rng.permutation(winners)[:q].tolist())
            elif pick == "best":
                challenged = set(winners[np.argsort(F[winners], kind="stable")[:q]].tolist())
            else:
                score = np.array([(F[l] - F[w]) / spread if spread > 0 else 0.0 for w, l in pairs]) / (1 + streak[winners])
                challenged = set(winners[np.argsort(score, kind="stable")[:q]].tolist())

        stop = False
        for w, l in pairs:
            if w in challenged:
                r = rng.random(dim)
                a, b = _two_others(N, w, rng)
                step = rng.random() * (X[a] - X[b])
                u = X[w] + step if w == g_best else X[w] + r * (X[g_best] - X[w]) + step
                u = mirror_bound(u, lb, ub)
                fu = problem.evaluate(u)
                stats["challenges"] += 1
                if fu < F[w]:
                    X[w], F[w] = u, fu
                    streak[w] += 1
                    stats["accepted"] += 1
                    consider(w)
                else:
                    streak[w] = 0
                if problem.n_evals >= max_fes:
                    stop = True
                    break
            else:
                streak[w] += 1
            streak[l] = 0

            r1, r2, r3 = rng.random(dim), rng.random(dim), rng.random(dim)
            V[l] = r1 * V[l] + r2 * (X[w] - X[l]) + phi * r3 * (Xmean - X[l])
            X[l] = mirror_bound(X[l] + V[l], lb, ub)
            F[l] = problem.evaluate(X[l])
            consider(l)
            if problem.n_evals >= max_fes:
                stop = True
                break
        hist_fes.append(problem.n_evals); hist_f.append(best_f)
        if stop:
            break

    res = RunResult(best_f=best_f, best_x=best_x, history_fes=hist_fes, history_best_f=hist_f,
                    algo="RQCSO", problem_name=getattr(problem, "name", ""), seed=seed)
    res.n_challenge, res.n_accepted = stats["challenges"], stats["accepted"]
    return res
