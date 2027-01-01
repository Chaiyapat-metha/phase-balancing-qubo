"""QAOA helpers (NB03 onward). Conventions (NB03 Section 1):

    |psi(γ, β)> = U_B(β_p) U_C(γ_p) ... U_B(β_1) U_C(γ_1) |+>^N
    U_C(γ) = exp(-i γ Σ_{i<j} J_ij Z_i Z_j)      J from helpers.qubo.loads_to_ising
    U_B(β) = exp(-i β Σ_i X_i)

PennyLane mapping: qml.IsingZZ(φ) = exp(-i φ/2 ZZ)  and  qml.RX(θ) = exp(-i θ/2 X)
so the angles you pass are NOT γ J and β directly (NB03·S1 step 0).
"""
from __future__ import annotations

import math
import numpy as np
from numpy.typing import ArrayLike
import pennylane as qml


def zz_p1(J: ArrayLike, gamma: float, beta: float, u: int, v: int) -> float:
    """Analytic <Z_u Z_v> for p = 1 QAOA on an Ising cost with no local fields
    (NB03·S1 step 7 formula). J is upper-triangular (J[i, j] for i < j); use
    Js = J + J.T to read J_uw for any order. Must equal sin(4β) sin(2γJ) at N = 2.
    """
    J = np.asarray(J, dtype=float)
    Js = J + J.T
    N = Js.shape[0]

    # ดึง index ของ w ทั้งหมดที่ไม่ใช่ u และ v
    ws = [w for w in range(N) if w != u and w != v]

    if len(ws) == 0:
        prod_u = prod_v = 1.0
        prod_plus = prod_minus = 1.0
    else:
        J_uw = Js[u, ws]
        J_vw = Js[v, ws]
        prod_u = float(np.prod(np.cos(2.0 * gamma * J_uw)))
        prod_v = float(np.prod(np.cos(2.0 * gamma * J_vw)))
        prod_plus = float(np.prod(np.cos(2.0 * gamma * (J_uw + J_vw))))
        prod_minus = float(np.prod(np.cos(2.0 * gamma * (J_uw - J_vw))))

    term1 = 0.5 * math.sin(4.0 * beta) * math.sin(2.0 * gamma * Js[u, v]) * (prod_u + prod_v)
    term2 = 0.5 * (math.sin(2.0 * beta) ** 2) * (prod_plus - prod_minus)
    return float(term1 - term2)


def cost_p1(J: ArrayLike, offset: float, gamma: float, beta: float) -> float:
    """<C>(γ, β) = offset + Σ_{i<j} J_ij <Z_i Z_j>, using zz_p1."""
    J = np.asarray(J, dtype=float)
    N = J.shape[0]
    total = float(offset)
    for i in range(N):
        for j in range(i + 1, N):
            total += float(J[i, j]) * zz_p1(J, gamma, beta, i, j)
    return total


def _apply_qaoa_layers(J: np.ndarray, gammas: ArrayLike, betas: ArrayLike) -> None:
    """สร้างวงจร QAOA (ใช้ร่วมกันระหว่าง qaoa_cost และ qaoa_probs)"""
    N = J.shape[0]
    gammas = np.atleast_1d(np.asarray(gammas, dtype=float))
    betas = np.atleast_1d(np.asarray(betas, dtype=float))

    # 1. Initial state: |+>^N
    for i in range(N):
        qml.Hadamard(wires=i)

    # 2. QAOA layers: U_C(γ) ตามด้วย U_B(β)
    for gamma, beta in zip(gammas, betas):
        # Cost layer: IsingZZ(2 * γ * J_ij)
        for i in range(N):
            for j in range(i + 1, N):
                if J[i, j] != 0.0:
                    qml.IsingZZ(2.0 * gamma * float(J[i, j]), wires=[i, j])
        # Mixer layer: RX(2 * β)
        for i in range(N):
            qml.RX(2.0 * beta, wires=i)


def qaoa_cost(J: ArrayLike, offset: float, gammas: ArrayLike, betas: ArrayLike) -> float:
    """<C> from a PennyLane circuit (default.qubit, exact expval), any depth p = len(gammas).
    Build H = Σ J_ij Z_i Z_j with qml.dot(coeffs, [qml.Z(i) @ qml.Z(j), ...]).
    Circuit: Hadamard on all wires; per layer: IsingZZ on every pair, then RX on every wire.
    """
    J = np.asarray(J, dtype=float)
    N = J.shape[0]
    coeffs, ops = [], []
    for i in range(N):
        for j in range(i + 1, N):
            coeffs.append(float(J[i, j]))
            ops.append(qml.Z(i) @ qml.Z(j))
    H = qml.dot(coeffs, ops)

    dev = qml.device("default.qubit", wires=N)

    @qml.qnode(dev)
    def circuit():
        _apply_qaoa_layers(J, gammas, betas)
        return qml.expval(H)

    return float(offset) + float(circuit())


def qaoa_probs(J: ArrayLike, gammas: ArrayLike, betas: ArrayLike) -> np.ndarray:
    """Same circuit as qaoa_cost but return qml.probs(wires=range(N)) (length 2^N,
    wire 0 = most significant bit, bit 0 ↔ s = +1)."""
    J = np.asarray(J, dtype=float)
    N = J.shape[0]
    dev = qml.device("default.qubit", wires=N)

    @qml.qnode(dev)
    def circuit():
        _apply_qaoa_layers(J, gammas, betas)
        return qml.probs(wires=range(N))

    return np.asarray(circuit(), dtype=float)