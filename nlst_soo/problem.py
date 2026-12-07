"""Single-objective rule-search problem: real-coded rules in Lung-RADS format, evaluated on one NLST network.

A solution is a vector x in [0, 1]^D, D = SLOTS * GENES. Each of the SLOTS clause slots has GENES genes:
    0 active        slot used when >= 0.5 (if no slot is active, the slot with the largest gene 0 is used)
    1 round         baseline / follow-up / any
    2 status        any / new / growing / new or growing
    3-5 attenuation solid, part-solid, ground-glass: included when >= 0.5 (if none, the largest)
    6 threshold     4.0-30.0 mm in 0.5-mm steps
    7 condition     none / spiculated / upper lobe / emphysema / >= 2 nodules / >= 3 nodules
Decoding keeps the active slots in order while the rule length (clauses plus conditions) stays within MAX_LENGTH;
a clause whose condition would exceed the limit is kept without it, and later clauses that do not fit are dropped.

Objective (minimized), with target sensitivity t = Sens(Lung-RADS v2022) + delta on the same screens:
    f(x) = FPR(R)                      if Sens(R) >= t
    f(x) = 1 + t - Sens(R)             otherwise
plus 1e-6 * length(R) as a tie-break (one false positive changes the FPR by about 2e-5). Every feasible rule is better
than every infeasible one, and among infeasible rules the one closer to the target is better.

Problem.__call__ counts distinct rules (a rule already evaluated is returned from a cache); the experiments
use Problem.f_rule through experiments/rule_problem.py, which counts every evaluation.
"""
import json
import os

import numpy as np

from .data import load
from .rules import Evaluator, load_rule, complexity, MAX_LENGTH, GRID_MIN, GRID_STEP

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SLOTS, GENES = 8, 8
D = SLOTS * GENES
N_GRID = 53                                             # 4.0 ... 30.0 mm
ROUNDS = ("baseline", "followup", "any")
STATUSES = ("all", "new", "growing", "new_or_growing")
ATTS = ("solid", "part_solid", "ggo")
CONDITIONS = (None, ("spiculated", True), ("upper_lobe", True), ("emphysema", True), ("min_nodules", 2), ("min_nodules", 3))


def _cat(u, n):
    return min(int(u * n), n - 1)


def decode(x):
    x = np.clip(np.asarray(x, float), 0.0, 1.0 - 1e-12).reshape(SLOTS, GENES)
    active = np.where(x[:, 0] >= 0.5)[0]
    if len(active) == 0:
        active = [int(np.argmax(x[:, 0]))]
    clauses, length = [], 0
    for s in active:
        g = x[s]
        if length + 1 > MAX_LENGTH:
            break
        att = [a for a, u in zip(ATTS, g[3:6]) if u >= 0.5] or [ATTS[int(np.argmax(g[3:6]))]]
        c = {"round": ROUNDS[_cat(g[1], 3)], "status": STATUSES[_cat(g[2], 4)], "attenuation": att,
             "min_size": GRID_MIN + GRID_STEP * min(int(round(g[6] * (N_GRID - 1))), N_GRID - 1)}
        cond = CONDITIONS[_cat(g[7], len(CONDITIONS))]
        if cond is not None and length + 2 <= MAX_LENGTH:
            c[cond[0]] = cond[1]
        clauses.append(c)
        length += 1 + (cond is not None and cond[0] in c)
    return {"clauses": clauses}


def key(rule):
    """Canonical key: clause order and duplicates do not change the rule's behavior on the data, but they change its
    length, so the key keeps the clause list as decoded (sorted) and its length."""
    return json.dumps(sorted(json.dumps(c, sort_keys=True) for c in rule["clauses"]))


class BudgetExhausted(Exception):
    pass


class Problem:
    """One instance: development network, sensitivity buffer delta and outcome ('all' or 'significant')."""

    def __init__(self, ds, network, delta=0.01, outcome="all", budget=5000, max_calls_factor=50):
        t = ds.subset((ds.screens.network == network).to_numpy())
        self.ev = Evaluator(t)
        bac = t.screens["bac"].to_numpy()
        self.keep = ~bac if outcome == "significant" else np.ones(len(bac), bool)
        self.case = self.ev.case[self.keep]
        v2022 = load_rule(os.path.join(ROOT, "rules", "comparators", "lungrads_v2022.json"))
        self.ref = self._rates(v2022)
        self.target = self.ref[0] + delta
        self.name = f"{network}_d{int(round(delta * 100))}_{outcome}"
        self.budget, self.max_calls = budget, max_calls_factor * budget
        self.cache, self.calls, self.history = {}, 0, []          # history: best f after each distinct evaluation

    def _rates(self, rule):
        pos = self.ev.screen_positive(rule)[self.keep]
        return pos[self.case].mean(), pos[~self.case].mean()

    def f_rule(self, rule):
        sens, fpr = self._rates(rule)
        base = fpr if sens >= self.target - 1e-12 else 1.0 + self.target - sens
        return base + 1e-6 * complexity(rule), sens, fpr

    def __call__(self, x):
        """Objective of one vector; raises BudgetExhausted when the budget of distinct rules is used up."""
        self.calls += 1
        if self.calls > self.max_calls:
            raise BudgetExhausted
        rule = decode(x)
        k = key(rule)
        if k not in self.cache:
            if len(self.cache) >= self.budget:
                raise BudgetExhausted
            self.cache[k] = self.f_rule(rule)
            prev = self.history[-1] if self.history else np.inf
            self.history.append(float(min(prev, self.cache[k][0])))
        return self.cache[k][0]

    def evaluate(self, X):
        return np.array([self(x) for x in X])

    def best(self):
        k = min(self.cache, key=lambda k: self.cache[k][0])
        f, sens, fpr = self.cache[k]
        return {"f": float(f), "sensitivity": float(sens), "fpr": float(fpr), "feasible": bool(f < 1.0), "clauses": [json.loads(c) for c in json.loads(k)],
                "distinct": len(self.cache), "calls": self.calls}


_DS = None


def dataset():
    global _DS
    if _DS is None:
        _DS = load()
    return _DS
