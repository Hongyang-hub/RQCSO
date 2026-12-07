"""CEC2017 and CEC2022 test functions (official C code, built by benchmarks/build.sh) as Problem objects."""
from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CEC2017_DIR = os.path.abspath(
    os.path.join(_THIS_DIR, "..", "benchmarks", "CEC2017")
)
_CEC2017_DLL_PATH = os.path.join(_CEC2017_DIR, "cec17_test_func.so")

# F2 of CEC2017 was withdrawn by the organizers.
CEC2017_FUNC_IDS = [i for i in range(1, 31) if i != 2]
CEC2022_FUNC_IDS = list(range(1, 13))


@dataclass
class Problem:
    name: str
    dim: int
    lb: np.ndarray
    ub: np.ndarray
    optimum: float
    _eval_fn: Callable[[np.ndarray], float] = field(repr=False)
    n_evals: int = field(default=0, init=False)

    def evaluate(self, x: np.ndarray) -> float:
        self.n_evals += 1
        return float(self._eval_fn(np.asarray(x, dtype=np.float64)))

    def error(self, f: float) -> float:
        e = abs(f - self.optimum)
        return 0.0 if e <= 1e-8 else e

    def reset_counter(self) -> None:
        self.n_evals = 0


class _Cec2017Backend:
    """Calls the compiled CEC2017 test functions through ctypes."""

    def __init__(self, dll_path: str = _CEC2017_DLL_PATH):
        if not os.path.exists(dll_path):
            raise FileNotFoundError(
                f"CEC2017 library not found at {dll_path}. "
                "Run benchmarks/build.sh first."
            )
        self._dll = ctypes.CDLL(dll_path)
        self._dll.cec17_test_func.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self._dll.cec17_test_func.restype = None

    def evaluate(self, x: np.ndarray, func_num: int) -> float:
        # The library reads input_data/ relative to the working directory.
        nx = len(x)
        x_arr = (ctypes.c_double * nx)(*x.tolist())
        f_arr = (ctypes.c_double * 1)(0.0)
        prev_cwd = os.getcwd()
        try:
            os.chdir(_CEC2017_DIR)
            self._dll.cec17_test_func(x_arr, f_arr, ctypes.c_int(nx), ctypes.c_int(1), ctypes.c_int(func_num))
        finally:
            os.chdir(prev_cwd)
        return f_arr[0]


_cec2017_backend: _Cec2017Backend | None = None


def _get_cec2017_backend() -> _Cec2017Backend:
    global _cec2017_backend
    if _cec2017_backend is None:
        _cec2017_backend = _Cec2017Backend()
    return _cec2017_backend


def make_cec2017_problem(func_num: int, dim: int) -> Problem:
    if func_num == 2:
        raise ValueError("F2 of CEC2017 was withdrawn by the organizers.")
    backend = _get_cec2017_backend()
    lb = np.full(dim, -100.0)
    ub = np.full(dim, 100.0)
    optimum = float(func_num * 100)

    def _eval(x: np.ndarray, _fn=func_num) -> float:
        return backend.evaluate(x, _fn)

    return Problem(name=f"CEC2017-F{func_num}", dim=dim, lb=lb, ub=ub, optimum=optimum, _eval_fn=_eval)


_CEC2022_DIR = os.path.abspath(os.path.join(_THIS_DIR, "..", "benchmarks", "CEC2022"))
_CEC2022_OPTIMA = (300, 400, 600, 800, 900, 1800, 2000, 2200, 2300, 2400, 2600, 2700)
_cec2022_lib = None


def make_cec2022_problem(func_num: int, dim: int) -> Problem:
    """Official CEC2022 code, compiled for Linux (benchmarks/CEC2022/cec22_test_func_linux.cpp)."""
    global _cec2022_lib
    if _cec2022_lib is None:
        _cec2022_lib = ctypes.CDLL(os.path.join(_CEC2022_DIR, "cec22_test_func.so"))
        _cec2022_lib.cec22_c.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
                                         ctypes.c_int, ctypes.c_int, ctypes.c_int]
        _cec2022_lib.cec22_c.restype = None

    def _eval(x: np.ndarray, _fn=func_num) -> float:
        nx = len(x)
        x_arr = (ctypes.c_double * nx)(*x.tolist())
        f_arr = (ctypes.c_double * 1)(0.0)
        prev = os.getcwd()
        try:
            os.chdir(_CEC2022_DIR)
            _cec2022_lib.cec22_c(x_arr, f_arr, ctypes.c_int(nx), ctypes.c_int(1), ctypes.c_int(_fn))
        finally:
            os.chdir(prev)
        return f_arr[0]

    return Problem(name=f"CEC2022-F{func_num}", dim=dim, lb=np.full(dim, -100.0), ub=np.full(dim, 100.0),
                   optimum=float(_CEC2022_OPTIMA[func_num - 1]), _eval_fn=_eval)


def get_cec2017_suite(dims=(30, 50)) -> list[Problem]:
    return [make_cec2017_problem(f, d) for d in dims for f in CEC2017_FUNC_IDS]


def get_cec2022_suite(dims=(10, 20)) -> list[Problem]:
    return [make_cec2022_problem(f, d) for d in dims for f in CEC2022_FUNC_IDS]

