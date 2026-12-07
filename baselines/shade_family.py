"""L-SHADE, jSO and NL-SHADE-LBC, ported from the authors' published source code.

Sources (CEC2017 bound-constrained competition package, github.com/P-N-Suganthan/CEC2017-BoundContrained,
"Codes-of-Top-Methods-and-results.zip"):
  * jSO: Brest, Maucec & Boskovic (CEC 2017), C++ file lshade.cc / main.cc of "jSO-SOURCE-RESULTS-29May2017".
    That file is Tanabe & Fukunaga's L-SHADE (CEC 2014) with the jSO changes marked "// jSO", "// iL-SHADE" and
    "// JANEZ"; L-SHADE below is that same code with those changes reverted to the commented-out L-SHADE lines and
    the L-SHADE settings of main.cc (NP = 18 D, H = 6, archive rate 2.6, p = 0.11).

Deviations from the source code, all forced by the evaluation interface:
  * evaluations stop exactly at max_fes (the C++ codes evaluate the whole last generation);
  * the CEC "error below 1e-8 counts as 0" rule is not applied to fitness values (fitness is recorded as is).
"""
from __future__ import annotations

import numpy as np

from rqcso.common import RunResult, make_rng

NP_MIN = 4


class _Stop(Exception):
    pass


class _Tracker:
    """Counts evaluations against max_fes and keeps the best-so-far solution."""

    def __init__(self, problem, max_fes):
        self.p, self.max_fes = problem, max_fes
        self.best_f, self.best_x = np.inf, None
        self.hist_fes, self.hist_f = [], []

    @property
    def nfes(self):
        return self.p.n_evals

    def __call__(self, x):
        if self.p.n_evals >= self.max_fes:
            raise _Stop
        f = self.p.evaluate(x)
        if f < self.best_f:
            self.best_f, self.best_x = f, np.array(x, copy=True)
        return f

    def log(self):
        self.hist_fes.append(self.p.n_evals)
        self.hist_f.append(self.best_f)


def _midpoint_repair(child, parent, lb, ub):
    """modifySolutionWithParentMedium of the C++ source."""
    child = child.copy()
    lo, hi = child < lb, child > ub
    child[lo] = (lb[lo] + parent[lo]) / 2.0
    child[hi] = (ub[hi] + parent[hi]) / 2.0
    return child


def _mem_pair(v):
    """Initial memory value(s): a scalar sets M_F = M_CR, a pair is (M_F, M_CR)."""
    if isinstance(v, (tuple, list)):
        return float(v[0]), float(v[1])
    return float(v), float(v)


def _cauchy(rng, mu):
    return mu + 0.1 * np.tan(np.pi * (rng.random() - 0.5))


# ---------------------------------------------------------------------------------------------------------------
# L-SHADE and jSO (one code base, as in the jSO C++ source)
# ---------------------------------------------------------------------------------------------------------------
def _lshade_core(problem, max_fes, seed, jso, pop_size=None, init_mem=None, fixed_slot=0.9):
    rng = make_rng(seed)
    D, lb, ub = problem.dim, problem.lb, problem.ub
    if jso:
        np_init = int(round(np.sqrt(D) * np.log(D) * 25)) if pop_size is None else pop_size
        H, arc_rate, p_rate0 = 5, 1.0, 0.25
        m_sf, m_cr = np.full(H, 0.3), np.full(H, 0.8)
    else:
        np_init = int(round(18 * D)) if pop_size is None else pop_size
        H, arc_rate, p_rate0 = 6, 2.6, 0.11
        m_sf, m_cr = np.full(H, 0.5), np.full(H, 0.5)
    if init_mem is not None:                     # non-default initial memories: a scalar or (M_F, M_CR)
        mf0, mcr0 = _mem_pair(init_mem)
        m_sf, m_cr = np.full(H, mf0), np.full(H, mcr0)
    slot_f, slot_cr = _mem_pair(fixed_slot)
    ev = _Tracker(problem, max_fes)
    NP, np_max = np_init, np_init
    arc_size = int(round(NP * arc_rate))
    p_rate = p_rate0
    p_num = int(round(NP * p_rate))
    archive = np.empty((0, D))
    mem_pos = 0

    pop = lb + rng.random((NP, D)) * (ub - lb)
    fit = np.empty(NP)
    try:
        for i in range(NP):
            fit[i] = ev(pop[i])
        ev.log()
        while ev.nfes < max_fes:
            order = np.argsort(fit, kind="stable")
            nfes0 = ev.nfes
            sf, cr = np.empty(NP), np.empty(NP)
            children = np.empty((NP, D))
            for t in range(NP):
                r = rng.integers(H)
                if jso and r == H - 1:
                    mu_sf, mu_cr = slot_f, slot_cr
                else:
                    mu_sf, mu_cr = m_sf[r], m_cr[r]
                if mu_cr < 0:
                    cr[t] = 0.0
                else:
                    cr[t] = min(max(rng.normal(mu_cr, 0.1), 0.0), 1.0)
                if jso:
                    if nfes0 < 0.25 * max_fes and cr[t] < 0.7:
                        cr[t] = 0.7
                    if nfes0 < 0.50 * max_fes and cr[t] < 0.6:
                        cr[t] = 0.6
                f = _cauchy(rng, mu_sf)
                while f <= 0.0:
                    f = _cauchy(rng, mu_sf)
                sf[t] = min(f, 1.0)
                if jso and nfes0 < 0.6 * max_fes and sf[t] > 0.7:
                    sf[t] = 0.7
                pb = order[rng.integers(p_num)]
                if jso:
                    while nfes0 < 0.5 * max_fes and pb == t:
                        pb = order[rng.integers(p_num)]
                # current-to-pbest/1/bin with archive
                jf = sf[t]
                if jso:
                    jf = sf[t] * (0.7 if nfes0 < 0.2 * max_fes else 0.8 if nfes0 < 0.4 * max_fes else 1.2)
                r1 = rng.integers(NP)
                while r1 == t:
                    r1 = rng.integers(NP)
                r2 = rng.integers(NP + len(archive))
                while r2 == t or r2 == r1:
                    r2 = rng.integers(NP + len(archive))
                x_r2 = archive[r2 - NP] if r2 >= NP else pop[r2]
                jrand = rng.integers(D)
                mask = rng.random(D) < cr[t]
                mask[jrand] = True
                mutant = pop[t] + jf * (pop[pb] - pop[t]) + sf[t] * (pop[r1] - x_r2)
                child = np.where(mask, mutant, pop[t])
                children[t] = _midpoint_repair(child, pop[t], lb, ub)
            child_fit = np.empty(NP)
            for t in range(NP):
                child_fit[t] = ev(children[t])
            ev.log()
            # generation alternation
            s_sf, s_cr, dif = [], [], []
            for t in range(NP):
                if child_fit[t] == fit[t]:
                    pop[t], fit[t] = children[t], child_fit[t]
                elif child_fit[t] < fit[t]:
                    dif.append(abs(fit[t] - child_fit[t]))
                    s_sf.append(sf[t]); s_cr.append(cr[t])
                    if arc_size > 1:
                        if len(archive) < arc_size:
                            archive = np.vstack([archive, pop[t]])
                        else:
                            archive[rng.integers(arc_size)] = pop[t]
                    pop[t], fit[t] = children[t], child_fit[t]
            if s_sf:
                w = np.array(dif) / np.sum(dif)
                s_sf, s_cr = np.array(s_sf), np.array(s_cr)
                old_sf, old_cr = m_sf[mem_pos], m_cr[mem_pos]
                m_sf[mem_pos] = np.sum(w * s_sf ** 2) / np.sum(w * s_sf)
                tsc = np.sum(w * s_cr)
                m_cr[mem_pos] = -1.0 if tsc == 0 else np.sum(w * s_cr ** 2) / tsc
                if jso:
                    m_sf[mem_pos] = (m_sf[mem_pos] + old_sf) / 2.0
                    m_cr[mem_pos] = (m_cr[mem_pos] + old_cr) / 2.0
                mem_pos = (mem_pos + 1) % H
            # linear population size reduction
            plan = int(round(((NP_MIN - np_max) / max_fes) * ev.nfes + np_max))
            if NP > plan:
                red = NP - plan
                if NP - red < NP_MIN:
                    red = NP - NP_MIN
                for _ in range(red):
                    worst = int(np.argmax(fit))
                    pop = np.delete(pop, worst, axis=0); fit = np.delete(fit, worst)
                    NP -= 1
                arc_size = int(NP * arc_rate)
                if len(archive) > arc_size:
                    archive = archive[:arc_size]
                if jso:
                    p_rate = p_rate0 * (1.0 - 0.5 * ev.nfes / max_fes)
                p_num = int(round(NP * p_rate))
                if p_num <= 1:
                    p_num = 2
    except _Stop:
        ev.log()
    return ev


def lshade(problem, max_fes, pop_size=None, seed=0, init_mem=None):
    ev = _lshade_core(problem, max_fes, seed, jso=False, pop_size=pop_size, init_mem=init_mem)
    return RunResult(best_f=ev.best_f, best_x=ev.best_x, history_fes=ev.hist_fes, history_best_f=ev.hist_f,
                     algo="L-SHADE", problem_name=getattr(problem, "name", ""), seed=seed)


def jso(problem, max_fes, pop_size=None, seed=0, init_mem=None, fixed_slot=0.9):
    ev = _lshade_core(problem, max_fes, seed, jso=True, pop_size=pop_size, init_mem=init_mem, fixed_slot=fixed_slot)
    return RunResult(best_f=ev.best_f, best_x=ev.best_x, history_fes=ev.hist_fes, history_best_f=ev.hist_f,
                     algo="jSO", problem_name=getattr(problem, "name", ""), seed=seed)


# ---------------------------------------------------------------------------------------------------------------
# NL-SHADE-LBC (Stanovov, Akhmedova & Semenkin, CEC 2022), ported from the authors' nl_shade_lbc.cpp in the CEC2022
# competition package (github.com/P-N-Suganthan/2022-SO-BO, Codes_of_Top_ranked_Algorithm/NL-SHADE-LBC).
# Settings of the source: NP = 23 D, NP_min = 4, memory size 20 D (M_CR = 0.9, M_F = 0.5), archive size = NP,
# non-linear population size reduction, rank-based Cr assignment, generalised Lehmer means with linearly changing
# bias (p_F: 3.5 -> 1.5, p_Cr: 1.0 -> 1.5, m = 1.5), up to 100 regenerations of an out-of-bounds trial before the
# midpoint repair. As in the source, the memory index used to regenerate F is the one drawn last in the generation.
# The source's RemoveWorst shifts the arrays without shrinking the search range between removals; here the intended
# behaviour, removing the worst individuals, is implemented.
# ---------------------------------------------------------------------------------------------------------------
def _mean_wl(x, delta, p, m):
    w = delta / delta.sum()
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        num = np.sum(w * np.power(x, p))
        den = np.sum(w * np.power(x, p - m))
    return num / den if abs(den) > 1e-6 else 0.5


def nl_shade_lbc(problem, max_fes, pop_size=None, seed=0, init_mem=None):
    rng = make_rng(seed)
    D, lb, ub = problem.dim, problem.lb, problem.ub
    np_max = int(23 * D) if pop_size is None else pop_size
    NP = np_max
    H = 20 * D
    m_cr, m_f = np.full(H, 0.9), np.full(H, 0.5)
    if init_mem is not None:
        mf0, mcr0 = _mem_pair(init_mem)
        m_cr, m_f = np.full(H, mcr0), np.full(H, mf0)
    mem_iter = 0
    arc_size = np_max
    archive = np.empty((0, D)); arc_fit = np.empty(0)
    ev = _Tracker(problem, max_fes)
    pop = lb + rng.random((NP, D)) * (ub - lb)
    fit = np.empty(NP)
    try:
        for i in range(NP):
            fit[i] = ev(pop[i])
        ev.log()
        mem_idx = 0
        while ev.nfes < max_fes:
            order = np.argsort(fit, kind="stable")
            back = np.empty(NP, dtype=int); back[order] = np.arange(NP)
            w_rank = np.exp(-np.arange(NP) / NP); w_rank /= w_rank.sum()
            psize = max(2, int(NP * (0.1 / max_fes * ev.nfes + 0.2)))
            f_gen, cr_gen = np.empty(NP), np.empty(NP)
            for t in range(NP):
                mem_idx = rng.integers(H)
                cr_gen[t] = min(1.0, max(0.0, rng.normal(m_cr[mem_idx], 0.1)))
                f = _cauchy(rng, m_f[mem_idx])
                while f <= 0:
                    f = _cauchy(rng, m_f[mem_idx])
                f_gen[t] = min(f, 1.0)
            cr_gen.sort()
            trials = np.empty((NP, D)); t_fit = np.empty(NP)
            s_cr, s_f, s_d = [], [], []
            for t in range(NP):
                for rep in range(100):
                    if rep > 0:
                        f = _cauchy(rng, m_f[mem_idx])
                        while f <= 0:
                            f = _cauchy(rng, m_f[mem_idx])
                        f_gen[t] = min(f, 1.0)
                    r0 = order[rng.integers(psize)]
                    for _ in range(25):
                        if r0 != t:
                            break
                        r0 = order[rng.integers(psize)]
                    for _ in range(25):
                        r1 = rng.integers(NP)
                        if r1 != r0:
                            break
                    if rng.random() > 0.5 or len(archive) == 0:
                        r2 = order[rng.choice(NP, p=w_rank)]
                        for _ in range(25):
                            if r2 != t and r2 != r0 and r2 != r1:
                                break
                            r2 = order[rng.choice(NP, p=w_rank)]
                        x_r2 = pop[r2]
                    else:
                        x_r2 = archive[rng.integers(len(archive))]
                    F = f_gen[t]
                    donor = pop[t] + F * (pop[r0] - pop[t]) + F * (pop[r1] - x_r2)
                    cr = cr_gen[back[t]]
                    mask = rng.random(D) < cr
                    mask[rng.integers(D)] = True
                    trial = np.where(mask, donor, pop[t])
                    if np.all(trial <= ub) and np.all(trial >= lb):
                        break
                trials[t] = _midpoint_repair(trial, pop[t], lb, ub)
                t_fit[t] = ev(trials[t])
                if t_fit[t] < fit[t]:
                    s_cr.append(cr); s_f.append(F); s_d.append(abs(fit[t] - t_fit[t]))
            ev.log()
            for t in range(NP):
                if t_fit[t] <= fit[t]:
                    if len(archive) < arc_size:
                        archive = np.vstack([archive, pop[t]]); arc_fit = np.append(arc_fit, fit[t])
                    elif arc_size > 0:
                        k = rng.integers(arc_size)
                        for _ in range(arc_size):
                            if arc_fit[k] >= fit[t]:
                                break
                            k = rng.integers(arc_size)
                        archive[k] = pop[t]; arc_fit[k] = fit[t]
                    pop[t], fit[t] = trials[t], t_fit[t]
            frac = ev.nfes / max_fes
            new_np = int(round((NP_MIN - np_max) * frac ** (1.0 - frac) + np_max))
            new_np = min(max(new_np, NP_MIN), np_max)
            arc_size = max(NP_MIN, int(round((NP_MIN - np_max) * frac ** (1.0 - frac) + np_max)))
            if len(archive) >= arc_size:
                archive, arc_fit = archive[:arc_size], arc_fit[:arc_size]
            if new_np < NP:
                keep = np.sort(np.argsort(fit, kind="stable")[:new_np])
                pop, fit = pop[keep], fit[keep]
                NP = new_np
            if s_f:
                sd = np.array(s_d)
                p_f = 1.5 + (3.5 - 1.5) * (max_fes - ev.nfes) / max_fes
                p_cr = 1.5 + (1.0 - 1.5) * (max_fes - ev.nfes) / max_fes
                m_f[mem_iter] = (m_f[mem_iter] + _mean_wl(np.array(s_f), sd, p_f, 1.5)) * 0.5
                m_cr[mem_iter] = (m_cr[mem_iter] + _mean_wl(np.array(s_cr), sd, p_cr, 1.5)) * 0.5
                mem_iter = (mem_iter + 1) % H
            else:
                m_f[mem_iter] = 0.5; m_cr[mem_iter] = 0.5
    except _Stop:
        ev.log()
    return RunResult(best_f=ev.best_f, best_x=ev.best_x, history_fes=ev.hist_fes, history_best_f=ev.hist_f,
                     algo="NL-SHADE-LBC", problem_name=getattr(problem, "name", ""), seed=seed)
