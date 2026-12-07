"""Red Queen competitive swarm optimizer (RQCSO).

    from rqcso import optimize
    result = optimize(problem, max_fes=10000, seed=0)   # problem: dim, lb, ub, evaluate(x)
"""
from .common import RunResult
from .rqcso import optimize, DEFAULT_PHI, DEFAULT_POP_SIZE, DEFAULT_RHO

__all__ = ["optimize", "RunResult", "DEFAULT_PHI", "DEFAULT_POP_SIZE", "DEFAULT_RHO"]
