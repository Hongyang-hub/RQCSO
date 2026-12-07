"""All algorithms, under the names used in results/*.csv.

Comparison: GA, DE, PSO (mealpy 3.0.3), L-SHADE, jSO, NL-SHADE-LBC (ports of the authors' code with the settings
of the original articles), CSO, MCSO, DMCACSO and RQCSO (rho = 0.7, test from half of the budget).
Ablation: RQCSO-start0, RQCSO-start0-matched (rho = 0.22), RQCSO-start0.25, RQCSO-start0.75, RQCSO-random,
RQCSO-best. Sensitivity: RQCSO-rho<r>; RQCSO-rho0.7 is RQCSO.
"""
import functools
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from rqcso import optimize                                                           # noqa: E402
from baselines import cso, mcso, dmcacso, shade_family, mealpy_wrappers              # noqa: E402

RHOS = (0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0)
ALGORITHMS = {
    "GA": mealpy_wrappers.ga,
    "DE": mealpy_wrappers.de,
    "PSO": mealpy_wrappers.pso,
    "L-SHADE": shade_family.lshade,
    "jSO": shade_family.jso,
    "NL-SHADE-LBC": shade_family.nl_shade_lbc,
    "CSO": cso.optimize,
    "MCSO": mcso.optimize,
    "DMCACSO": dmcacso.optimize,
    "RQCSO": optimize,
    **{f"RQCSO-rho{r}": functools.partial(optimize, rho=r) for r in RHOS},
    "RQCSO-start0": functools.partial(optimize, t_start=0.0),
    "RQCSO-start0-matched": functools.partial(optimize, rho=0.22, t_start=0.0),
    "RQCSO-start0.25": functools.partial(optimize, t_start=0.25),
    "RQCSO-start0.75": functools.partial(optimize, t_start=0.75),
    "RQCSO-random": functools.partial(optimize, pick="random"),
    "RQCSO-best": functools.partial(optimize, pick="best"),
}
SHADE = ("L-SHADE", "jSO", "NL-SHADE-LBC")
