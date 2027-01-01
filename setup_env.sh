#!/usr/bin/env bash
# One-shot environment setup for phase-balancing-qubo (macOS, no admin needed).
# Run from anywhere:   bash "/Users/chaiyapatmetha/Desktop/Quantum Project/phase-balancing-qubo/setup_env.sh"
#
# What it does
#   1. installs `uv` for your user (pip --user, from PyPI) if it is missing
#   2. uses uv to download Python 3.12 into ~/.local/share/uv (no admin, system Python untouched)
#   3. creates .venv/ in this folder and installs requirements.txt + ipykernel + pandapower
#   4. registers a Jupyter kernel "Python 3.12 (phase-balancing-qubo)" for VS Code
#   5. runs a quick import / solver / circuit check
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
echo "==> project: $ROOT"

# 1) uv ---------------------------------------------------------------------
if command -v uv >/dev/null 2>&1; then
    UV="uv"
elif python3 -m uv --version >/dev/null 2>&1; then
    UV="python3 -m uv"
else
    echo "==> installing uv for this user (pip --user)"
    python3 -m pip install --user --quiet uv
    UV="python3 -m uv"
fi
echo "==> $($UV --version)"

# 2) Python 3.12 -------------------------------------------------------------
$UV python install 3.12

# 3) venv + packages --------------------------------------------------------
if [ ! -x .venv/bin/python ]; then
    $UV venv --python 3.12 .venv
fi
$UV pip install --python .venv/bin/python -r requirements.txt ipykernel pandapower

# 4) Jupyter kernel for VS Code ---------------------------------------------
.venv/bin/python -m ipykernel install --user \
    --name phase-balancing-qubo \
    --display-name "Python 3.12 (phase-balancing-qubo)"

# keep the venv out of git
grep -qxF '.venv/' .gitignore || printf '\n.venv/\n' >> .gitignore

# 5) smoke test -------------------------------------------------------------
.venv/bin/python - <<'PY'
import sys, numpy, scipy, pandas, matplotlib, networkx, pennylane as qml
from scipy.optimize import milp, LinearConstraint, Bounds
print("python    ", sys.version.split()[0])
for m in (numpy, scipy, pandas, matplotlib, networkx, qml):
    print(f"{m.__name__:10s}", m.__version__)
r = milp(c=[1, 1], constraints=LinearConstraint([[1, 1]], 1, 2), bounds=Bounds(0, 1), integrality=[1, 1])
assert r.status == 0
dev = qml.device("default.qubit", wires=2)
@qml.qnode(dev)
def f():
    qml.Hadamard(0); qml.CNOT([0, 1]); return qml.expval(qml.Z(0) @ qml.Z(1))
assert abs(f() - 1) < 1e-9
print("smoke test OK: scipy.milp + PennyLane circuit")
PY

echo
echo "Done. In VS Code: open a notebook -> 'Select Kernel' (top right) ->"
echo "      'Jupyter Kernel...' -> 'Python 3.12 (phase-balancing-qubo)'"
echo "      (or 'Python Environments...' -> .venv). Then Restart + Run All."
