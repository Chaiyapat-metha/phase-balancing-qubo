"""Reusable code for the phase-balancing QUBO study.

Each module starts empty and is filled as the notebooks derive the method:
    data.py       load the test-feeder CSVs, build / save / load instances   (NB00)
    qubo.py       QUBO <-> Ising conversion, energy, imbalance               (NB01)
    classical.py  brute force, greedy flip, SA, Karmarkar-Karp, MILP         (NB02)
    quantum.py    QAOA circuits (PennyLane), training, sampling              (NB03-05)
    bench.py      fair-budget experiments, metrics, plots                    (NB05-06)
"""
