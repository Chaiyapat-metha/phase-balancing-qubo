from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def bits_to_spins(x: ArrayLike) -> NDArray[np.int_]:
    """Convert binary variables x in {0, 1} to Ising spins s = 1 - 2x in {+1, -1}."""
    x_arr = np.asarray(x, dtype=int)
    return 1 - 2 * x_arr


def spins_to_bits(s: ArrayLike) -> NDArray[np.int_]:
    """Convert Ising spins s in {+1, -1} to binary variables x = (1 - s) / 2."""
    s_arr = np.asarray(s)
    return np.rint((1 - s_arr) / 2).astype(int)


def loads_to_ising(
    P: ArrayLike,
    normalize: bool = False,
) -> tuple[NDArray[np.float64], float]:
    """Return (J, offset).
    J: N x N upper-triangular matrix with J[i, j] = 2 p_i p_j (i < j), diag = 0.
    normalize=True -> p = P / P.sum(), so C(s) in [0, 1].
    """
    p = np.asarray(P, dtype=np.float64)
    if normalize:
        p = p / p.sum()

    J = 2.0 * np.triu(np.outer(p, p), k=1)
    offset = float(np.sum(p ** 2))
    return J, offset


def loads_to_qubo(
    P: ArrayLike,
    normalize: bool = False,
) -> tuple[NDArray[np.float64], float]:
    """Return (Q, const).
    Q: N x N upper-triangular matrix with Q[i, i] = 4 p_i (p_i - S_p),
    Q[i, j] = 8 p_i p_j (i < j), and const = S_p^2.
    """
    p = np.asarray(P, dtype=np.float64)
    if normalize:
        p = p / p.sum()

    S_p = float(p.sum())
    Q = 8.0 * np.triu(np.outer(p, p), k=1)
    np.fill_diagonal(Q, 4.0 * p * (p - S_p))
    const = float(S_p ** 2)
    return Q, const


def ising_energy(
    s: ArrayLike,
    J: NDArray[np.float64],
    offset: float,
) -> float | NDArray[np.float64]:
    """Evaluate Ising cost: offset + s @ J @ s (supports 1D vector or 2D batch)."""
    s_arr = np.asarray(s, dtype=np.float64)
    if s_arr.ndim == 1:
        return float(offset + s_arr @ J @ s_arr)
    return offset + np.sum((s_arr @ J) * s_arr, axis=-1)


def qubo_energy(
    x: ArrayLike,
    Q: NDArray[np.float64],
    const: float,
) -> float | NDArray[np.float64]:
    """Evaluate QUBO cost: const + x @ Q @ x (supports 1D vector or 2D batch)."""
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim == 1:
        return float(const + x_arr @ Q @ x_arr)
    return const + np.sum((x_arr @ Q) * x_arr, axis=-1)


def imbalance(
    s: ArrayLike,
    P: ArrayLike,
) -> float | NDArray[np.float64]:
    """Compute fractional load imbalance: |sum(s_i P_i)| / sum(P_i)."""
    s_arr = np.asarray(s, dtype=np.float64)
    P_arr = np.asarray(P, dtype=np.float64)
    total = float(P_arr.sum())
    if s_arr.ndim == 1:
        return float(np.abs(s_arr @ P_arr) / total)
    return np.abs(s_arr @ P_arr) / total