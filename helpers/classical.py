from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
import math


def brute_force(P: ArrayLike, tol: float = 1e-9) -> dict[str, Any]:
    """Exhaustive search with s_0 = +1 fixed (2^(N-1) configs).
    Return dict: C_min, C_2nd, n_opt (in reduced space), s_opt (list of spin arrays).
    """
    P_arr = np.asarray(P, dtype=np.float64)
    N = len(P_arr)
    if N < 1:
        raise ValueError("P must contain at least 1 load.")

    n_configs = 1 << (N - 1)
    spins = np.empty((n_configs, N), dtype=np.int8)
    spins[:, 0] = 1

    if N > 1:
        ints = np.arange(n_configs, dtype=np.uint32)
        shifts = np.arange(N - 1, dtype=np.uint32)
        bits = ((ints[:, None] >> shifts) & 1).astype(np.int8)
        spins[:, 1:] = 1 - 2 * bits

    diff = spins @ P_arr
    C = diff ** 2

    C_min = float(C.min())
    opt_mask = C <= C_min + tol
    n_opt = int(opt_mask.sum())
    s_opt: list[NDArray[np.int8]] = [row.copy() for row in spins[opt_mask]]

    higher = C[C > C_min + tol]
    C_2nd = float(higher.min()) if higher.size > 0 else float("inf")

    return {
        "C_min": C_min,
        "C_2nd": C_2nd,
        "n_opt": n_opt,
        "s_opt": s_opt,
    }

# ---------------------------------------------------------------------------
# NB02·S1 — greedy 1-flip local search
# ---------------------------------------------------------------------------

def delta_flip(s: ArrayLike, P: ArrayLike, D: float) -> NDArray[np.float64]:
    """Cost change for flipping each spin, given the cached D = s·P.

    ΔC_i = 4 P_i (P_i - s_i D)      (NB02 Section 1, step 2)
    Returns shape (N,). O(N); never forms s^T J s.
    """
    P_arr = np.asarray(P, dtype=np.float64)
    s_arr = np.asarray(s, dtype=np.float64)
    return 4.0 * P_arr * (P_arr - s_arr * D)


def greedy_flip(
    P: ArrayLike,
    s0: ArrayLike | None = None,
    rng: np.random.Generator | None = None,
    rule: str = "best",
    tol: float | None = None,
    max_iter: int = 10_000,
    return_evals: bool = False,
):
    """1-flip local search on C(s) = (s·P)^2. Returns (s, C, n_flips),
    or (s, C, n_flips, n_evals) if return_evals=True.

    n_evals counts single-spin ΔC evaluations a sequential scan would need:
      best : N per step, including the final step that finds no improvement
      first: position of the first improving spin in a random scan order (N if none)
    With return_evals=False the RNG path is unchanged from the original version.

    rule="best"  : steepest descent, flip argmin_i ΔC_i each step.
    rule="first" : scan spins in a random order, flip the first i with ΔC_i < -tol.
    Accepts only strict improvements (ΔC_i < -tol), so plateaus (ΔC_i = 0, NB02
    step 6 example) stop the search instead of cycling.
    tol defaults to 1e-12 * S^2 (relative to the cost scale).
    """
    P_arr = np.asarray(P, dtype=np.float64)
    N = len(P_arr)
    if rng is None:
        rng = np.random.default_rng()
    if s0 is None:
        s = rng.choice(np.array([-1, 1], dtype=np.int8), size=N)
    else:
        s = np.asarray(s0, dtype=np.int8).copy()
    if tol is None:
        tol = 1e-12 * float(P_arr.sum()) ** 2
    if rule not in ("best", "first"):
        raise ValueError("rule must be 'best' or 'first'")

    D = float(s @ P_arr)
    n_flips = 0
    n_evals = 0
    for _ in range(max_iter):
        dC = delta_flip(s, P_arr, D)
        if rule == "best":
            n_evals += N
            i = int(np.argmin(dC))
            if dC[i] >= -tol:
                break
        elif return_evals:
            order = rng.permutation(N)
            hits = np.flatnonzero(dC[order] < -tol)
            if hits.size == 0:
                n_evals += N
                break
            n_evals += int(hits[0]) + 1
            i = int(order[hits[0]])
        else:
            improving = np.flatnonzero(dC < -tol)
            if improving.size == 0:
                break
            i = int(rng.choice(improving))   # = first hit of a uniformly random scan order
        D -= 2.0 * s[i] * P_arr[i]           # step 1: D' = D - 2 s_i P_i, O(1)
        s[i] = -s[i]
        n_flips += 1
    else:
        raise RuntimeError("greedy_flip hit max_iter without converging")

    D = float(s @ P_arr)                     # re-sync to remove accumulated float drift
    if return_evals:
        return s, D * D, n_flips, n_evals
    return s, D * D, n_flips

# ---------------------------------------------------------------------------
# NB02·S2 — random restarts + simulated annealing
# ---------------------------------------------------------------------------

def greedy_multistart(
    P: ArrayLike,
    budget: int,
    rng: np.random.Generator | None = None,
) -> tuple[NDArray[np.int8], float, int, int]:
    """Random-restart greedy (rule="best") under a fixed ΔC-evaluation budget.

    Keep starting greedy_flip(..., return_evals=True) from random s until the next
    run would exceed `budget` evals. Return (s_best, C_best, n_starts, evals_used).
    Rule: a run that would overshoot the budget is NOT counted (stop before it).
    Hint: you cannot know a run's cost before running it -> run it, then decide
          whether to keep it (evals_used + e <= budget) or stop.
    """
    P_arr = np.asarray(P, dtype=np.float64)
    if rng is None:
        rng = np.random.default_rng()

    s_best = np.empty(0, dtype=np.int8)
    C_best = float("inf")
    n_starts = 0
    evals_used = 0

    while evals_used < budget:
        s, C, _, e = greedy_flip(P_arr, rng=rng, rule="best", return_evals=True)
        if evals_used + e > budget:
            break
        evals_used += e
        n_starts += 1
        if C < C_best:
            C_best = C
            s_best = s

    return s_best, C_best, n_starts, evals_used


def simulated_annealing(
    P: ArrayLike,
    budget: int,
    T0: float,
    T_end: float,
    rng: np.random.Generator | None = None,
    s0: ArrayLike | None = None,
    return_trace: bool = False,
):
    """Single-flip Metropolis SA on C(s) = (s·P)^2 with a geometric schedule.

    budget = number of proposals = number of ΔC evaluations (1 eval each, O(1)).
    Step k (k = 0..budget-1): T_k = T0 * (T_end / T0) ** (k / (budget - 1))
      1. pick i uniformly at random
      2. dC = 4 P_i (P_i - s_i D)                      (scalar, from NB02·S1)
      3. accept if dC <= 0, else with probability exp(-dC / T_k)
      4. if accepted: D -= 2 s_i P_i ; s_i = -s_i ; track the best (s, C) seen
    Return (s_best, C_best, n_accepted), plus a trace array of C per step if
    return_trace=True.
    """
    P_arr = np.asarray(P, dtype=np.float64)
    N = len(P_arr)
    if rng is None:
        rng = np.random.default_rng()
    if s0 is None:
        s = rng.choice(np.array([-1, 1], dtype=np.int8), size=N)
    else:
        s = np.asarray(s0, dtype=np.int8).copy()

    D = float(s @ P_arr)
    C = D * D
    s_best = s.copy()
    C_best = C
    n_accepted = 0

    if budget > 1:
        temps = T0 * (T_end / T0) ** (np.arange(budget, dtype=np.float64) / (budget - 1))
    else:
        temps = np.full(budget, T0, dtype=np.float64)

    trace = np.empty(budget, dtype=np.float64) if return_trace else None

    for k in range(budget):
        i = int(rng.integers(0, N))
        dC = 4.0 * P_arr[i] * (P_arr[i] - s[i] * D)

        if dC <= 0.0 or rng.random() < math.exp(-dC / temps[k]):
            D -= 2.0 * s[i] * P_arr[i]
            s[i] = -s[i]
            C = D * D
            n_accepted += 1
            if C < C_best:
                C_best = C
                s_best = s.copy()

        if trace is not None:
            trace[k] = C

    C_best = float((s_best @ P_arr) ** 2)  # re-sync เพื่อตัด floating-point drift

    if return_trace:
        return s_best, C_best, n_accepted, trace
    return s_best, C_best, n_accepted
