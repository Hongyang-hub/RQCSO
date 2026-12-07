"""The lung cancer screening rule problem in the interface of cec_problems.Problem (dim, lb, ub, evaluate, n_evals).

A solution x in [0, 1]^64 is decoded into a Lung-RADS-format rule (nlst_soo/problem.py). Objective, minimised:
the false-positive rate on the development network if the sensitivity reaches the target (Lung-RADS v2022 plus delta),
otherwise 1 + (target - sensitivity); plus 1e-6 times the rule length. Every call counts as one evaluation.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from nlst_soo.problem import Problem as _RuleObjective, decode, dataset, D   # noqa: E402
from nlst_soo.rules import complexity                                        # noqa: E402

NETWORKS = ("LSS", "ACRIN")
DELTAS = (0.0, 0.01, 0.02)
OUTCOMES = ("all", "significant")
INSTANCES = [(n, dl, o) for n in NETWORKS for dl in DELTAS for o in OUTCOMES]
_cache = {}


def instance_name(network, delta, outcome):
    return f"{network}_d{int(round(delta * 100))}_{outcome}"


def _objective(network, delta, outcome):
    k = (network, delta, outcome)
    if k not in _cache:
        _cache[k] = _RuleObjective(dataset(), network, delta, outcome, budget=10 ** 12, max_calls_factor=1)
    return _cache[k]


class RuleProblem:
    def __init__(self, network, delta, outcome):
        self.obj = _objective(network, delta, outcome)
        self.dim, self.lb, self.ub = D, np.zeros(D), np.ones(D)
        self.name = instance_name(network, delta, outcome)
        self.optimum = 0.0
        self.n_evals = 0

    def evaluate(self, x):
        self.n_evals += 1
        return float(self.obj.f_rule(decode(x))[0])

    def error(self, f):
        return f


def describe(x, network, delta, outcome):
    """Rule, its development values and its values on the other network (test), with Lung-RADS v2022 there."""
    rule = decode(x)
    dev = _objective(network, delta, outcome)
    f, sens, fpr = dev.f_rule(rule)
    other = NETWORKS[1 - NETWORKS.index(network)]
    test = _objective(other, delta, outcome)
    t_sens, t_fpr = test._rates(rule)
    return {"rule": json.dumps(rule), "length": complexity(rule), "dev_f": f, "dev_sens": sens, "dev_fpr": fpr,
            "feasible": bool(f < 1.0), "target": dev.target, "test_network": other, "test_sens": float(t_sens),
            "test_fpr": float(t_fpr), "test_ref_sens": float(test.ref[0]), "test_ref_fpr": float(test.ref[1])}
