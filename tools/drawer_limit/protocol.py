"""Read the shared direct-reversal drawer protocol used by the M2 runners."""

import json
from pathlib import Path

import numpy as np


def represented_root_xyz(position, world_offset):
    """Express the nominal local pose after PhysX's float32 world/local conversion."""
    offset = np.asarray(world_offset, dtype=np.float32)
    return (offset + np.asarray(position, dtype=np.float32)) - offset


def load_protocol(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data["case"] != "drawer-direct-v1":
        raise ValueError(f"Unknown drawer protocol: {data['case']}")
    if (data["sim_hz"], data["control_hz"]) != (240, 60):
        raise ValueError("drawer-direct-v1 requires 240 Hz physics and 60 Hz control")
    if [phase["name"] for phase in data["phases"]] != ["open", "closed"]:
        raise ValueError(
            "Expected an opening phase immediately followed by a closing phase"
        )
    return data
