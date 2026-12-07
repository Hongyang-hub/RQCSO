"""Result container, random number generator and boundary handling shared by all algorithms."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class RunResult:
    best_f: float
    best_x: np.ndarray
    history_fes: list = field(default_factory=list)
    history_best_f: list = field(default_factory=list)
    algo: str = ""
    problem_name: str = ""
    seed: int = 0
    n_challenge: int = 0
    n_accepted: int = 0


def mirror_bound(x: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> np.ndarray:
    """Reflect out-of-bound components back inside [lb, ub] (the boundary handling of CSO)."""
    x = np.array(x, dtype=np.float64, copy=True)
    width = ub - lb
    above = x > ub
    if np.any(above):
        n = np.floor((x[above] - ub[above]) / width[above])
        mirror_range = (x[above] - ub[above]) - n * width[above]
        x[above] = ub[above] - mirror_range
    below = x < lb
    if np.any(below):
        n = np.floor((lb[below] - x[below]) / width[below])
        mirror_range = (lb[below] - x[below]) - n * width[below]
        x[below] = lb[below] + mirror_range
    # Clip in case one reflection is not enough.
    return np.clip(x, lb, ub)


def clip_bound(x: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> np.ndarray:
    return np.clip(x, lb, ub)


def make_rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)
