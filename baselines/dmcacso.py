"""DMCACSO: competitive swarm optimizer with dynamic multi-competitions and convergence accelerator.

Huang, C., Wu, D., Zhou, X., Song, Y., Chen, H., & Deng, W. (2024). Applied Soft Computing, 167, 112252.
Implemented from Section 3.2, Fig. 2 and Algorithm 1 of the original article.

One generation (Algorithm 1, lines 7-29):
  * competition 1: random pairs of the whole swarm -> winners and losers;
  * competition 2: random pairs among the winners -> W (winners) and L1 (losers);
  * competitions 3..M: the losers of competition 1 keep competing in random pairs; the winners of competition k form
    layer L_{k-1} and the losers go on, so that the losers of competition M form L_M, of size ceil(m / 2^(M-1));
  * only L_M is updated (one draw per generation decides the equation): with probability PM = 0.9 by Eq. (6),
      v = r1 v + r2 (x_WL1 - x) + phi1 (x_W - x),
    where x_WL1 is drawn from the winners of competition 1 (W and L1) and x_W from W; otherwise by Eq. (8),
      v = r1 v + r2 (x_Lk - x) + phi1 (x_W - x),
    where x_Lk is drawn from the layers better than L_M (L1 ... L_{M-1}); then x = x + v (Eq. 7);
  * convergence accelerator: if g > T1 and the best fitness has not changed over the last T1 generations, every
    particle of L1 is updated, by Eq. (9) (r > p(t): learn from its competition-2 winner and the swarm mean) or by
    Eq. (11) (r <= p(t): learn from its competition-2 winner and an individual of the top p(t) fraction); p(t) is the
    mean fitness of that top fraction divided by the mean fitness of the swarm, limited to [0, 1], p(0) = 0.5;
  * M is kept when r = (f_last - f_current) / |f_last| > 1/5 and redrawn from S otherwise (Eq. 5).
Parameters of the original article: phi1 = phi2 = phi3 = 0.3, T1 = 1000, S = {3, ..., 7}, PM = 0.9, p(0) = 0.5; S is restricted to
the values with ceil(m / 2^(M-1)) >= 5, as the original article recommends (for m = 100: S = {3, 4, 5}).
Not specified in the original article and chosen here: positions outside the bounds are clipped; x_WL1, x_W, x_Lk and the top-p
individual are drawn uniformly at random for each updated particle.
"""
from __future__ import annotations

import math

import numpy as np

from rqcso.common import RunResult, make_rng, clip_bound

DEFAULT_POP_SIZE = 100
PHI1 = PHI2 = PHI3 = 0.3
T1 = 1000
S_CANDIDATES = (3, 4, 5, 6, 7)
PM = 0.9
P0 = 0.5


def _compete(idx, F, rng):
    """Random pairs; returns (winners, losers, winner-of-each-loser). An odd particle out joins the winners."""
    idx = rng.permutation(idx)
    n = len(idx) // 2
    a, b = idx[:n], idx[n:2 * n]
    a_wins = F[a] <= F[b]
    win, lose = np.where(a_wins, a, b), np.where(a_wins, b, a)
    if len(idx) % 2:
        win = np.append(win, idx[-1])
    return win, lose, dict(zip(lose.tolist(), np.where(a_wins, a, b).tolist()))


def optimize(problem, max_fes: int, pop_size: int = DEFAULT_POP_SIZE, seed: int = 0) -> RunResult:
    rng = make_rng(seed)
    dim, lb, ub = problem.dim, problem.lb, problem.ub
    m = pop_size
    S = [M for M in S_CANDIDATES if math.ceil(m / 2 ** (M - 1)) >= 5] or [min(S_CANDIDATES)]

    X = lb + rng.random((m, dim)) * (ub - lb)
    V = np.zeros((m, dim))
    F = np.array([problem.evaluate(X[i]) for i in range(m)])
    gbest_f = float(F.min()); gbest_x = X[int(np.argmin(F))].copy()
    hist_fes, hist_f = [problem.n_evals], [gbest_f]
    best_log = [gbest_f]                                   # best fitness after each generation
    M = int(rng.choice(S))
    p = P0
    g = 0

    def evaluate(i):
        nonlocal gbest_f, gbest_x
        F[i] = problem.evaluate(X[i])
        if F[i] < gbest_f:
            gbest_f, gbest_x = float(F[i]), X[i].copy()
        return problem.n_evals >= max_fes

    stop = False
    while problem.n_evals < max_fes and not stop:
        f_last = gbest_f
        # dynamic multiple competitions
        w1, l1st, _ = _compete(np.arange(m), F, rng)              # competition 1
        W, L1, l1_winner = _compete(w1, F, rng)                    # competition 2
        layers = []                                                # L2 ... L_{M-1}
        chain = l1st
        for _ in range(M - 2):                                     # competitions 3 ... M
            if len(chain) < 2:
                break
            up, chain, _ = _compete(chain, F, rng)
            layers.append(up)
        LM = chain
        better = np.concatenate([L1] + layers) if layers else L1
        use_eq6 = rng.random() < PM
        for i in LM:
            r1, r2 = rng.random(dim), rng.random(dim)
            x_w = X[W[rng.integers(len(W))]]
            if use_eq6:
                ex = X[w1[rng.integers(len(w1))]]
            else:
                ex = X[better[rng.integers(len(better))]]
            V[i] = r1 * V[i] + r2 * (ex - X[i]) + PHI1 * (x_w - X[i])
            X[i] = clip_bound(X[i] + V[i], lb, ub)
            if evaluate(i):
                stop = True
                break
        # convergence accelerator
        if not stop and g > T1 and best_log[-1] - best_log[-1 - T1] == 0:
            mean = X.mean(axis=0)
            k = max(1, int(math.ceil(p * m)))
            top = np.argsort(F)[:k]
            for i in L1:
                r1, r2, r3 = rng.random(dim), rng.random(dim), rng.random(dim)
                x_w = X[l1_winner[int(i)]]
                if rng.random() > p:
                    V[i] = r1 * V[i] + r2 * (x_w - X[i]) + PHI2 * r3 * (mean - X[i])
                else:
                    V[i] = r1 * V[i] + r2 * (x_w - X[i]) + PHI3 * r3 * (X[top[rng.integers(k)]] - X[i])
                X[i] = clip_bound(X[i] + V[i], lb, ub)
                if evaluate(i):
                    stop = True
                    break
        # p(t), Eq. (13)
        k = max(1, int(math.ceil(p * m)))
        f_avg = float(F.mean())
        p = float(np.clip(np.sort(F)[:k].mean() / f_avg, 0.0, 1.0)) if f_avg != 0 else p
        # M for the next generation, Eq. (5) and the 1/5 rule
        r = (f_last - gbest_f) / abs(f_last) if f_last != 0 else 0.0
        if r <= 0.2:
            M = int(rng.choice(S))
        g += 1
        best_log.append(gbest_f)
        hist_fes.append(problem.n_evals); hist_f.append(gbest_f)

    return RunResult(best_f=gbest_f, best_x=gbest_x, history_fes=hist_fes, history_best_f=hist_f,
                     algo="DMCACSO", problem_name=getattr(problem, "name", ""), seed=seed)
