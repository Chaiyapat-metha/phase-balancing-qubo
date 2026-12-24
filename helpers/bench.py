"""Fair-budget experiment helpers (NB02·S4 onward; reused in NB05–06).

Budget unit everywhere = number of single-spin ΔC evaluations (NB02·S1 Takeaway Q3).
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from helpers.classical import greedy_multistart, simulated_annealing

METHODS = ("multistart", "SA")


def sa_temperatures(
    P: ArrayLike,
    rng: np.random.Generator,
    chi0: float = 0.8,
    eps: float = 1e-3,
    n_samples: int = 4000,
) -> tuple[float, float]:
    """(T0, T_end) from NB02·S2 step 3.
    T0    = <ΔC+> / ln(1/chi0), <ΔC+> estimated from random (s, i) pairs
    T_end = 4 P_min^2 / ln(1/eps)
    """
    P = np.asarray(P, dtype=float); N = len(P)
    s = rng.choice([-1, 1], size=(n_samples, N)); i = rng.integers(N, size=n_samples)
    dC = 4 * P[i] * (P[i] - s[np.arange(n_samples), i] * (s @ P))
    T0 = dC[dC > 0].mean() / np.log(1.0 / chi0)
    T_end = 4.0 * P.min() ** 2 / np.log(1.0 / eps)
    return float(T0), float(T_end)


def solve_once(
    method: str,
    P: ArrayLike,
    budget: int,
    rng: np.random.Generator,
    temps: tuple[float, float] | None = None,
) -> float:
    """One run of `method` under `budget` ΔC evals. Returns the best C found."""
    if method == "multistart":
        return float(greedy_multistart(P, budget, rng=rng)[1])
    if method == "SA":
        if temps is None:
            raise ValueError("SA needs temps=(T0, T_end); compute once per instance")
        return float(simulated_annealing(P, budget, temps[0], temps[1], rng=rng)[1])
    raise ValueError(f"unknown method {method!r}")


def gap_W(C: float | np.ndarray, C_min: float) -> float | np.ndarray:
    """Optimality gap in W: |D| - |D_opt| (P in kW → ×1000)."""
    return 1000.0 * (np.sqrt(C) - np.sqrt(C_min))


def is_hit(C: float | np.ndarray, C_min: float, tol: float = 1e-9) -> bool | np.ndarray:
    """True if C reaches the known optimum."""
    return np.asarray(C) <= C_min + tol
