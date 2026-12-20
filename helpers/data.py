from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def load_instances(
    path: str | Path,
    decimals: int = 3,
) -> list[dict[str, Any]]:
    """Load instances.json; round P_kW to `decimals` (3 -> 1 W) to strip float32 noise.
    Returns list of dicts with P_kW as np.ndarray."""
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as f:
        raw_instances = json.load(f)

    instances: list[dict[str, Any]] = []
    for item in raw_instances:
        P_kW = np.asarray(item["P_kW"], dtype=np.float64)
        if decimals is not None:
            P_kW = np.round(P_kW, decimals=decimals)

        instances.append({
            **item,
            "P_kW": P_kW,
        })

    return instances