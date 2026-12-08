"""Read the shared direct-reversal drawer protocol used by the M2 runners."""

import json
from pathlib import Path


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
