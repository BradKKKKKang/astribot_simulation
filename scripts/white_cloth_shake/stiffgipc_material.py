"""Navy towel demo material and shared native helpers."""
import json
from pathlib import Path

from src.stiffgipc.material import (
    configure_native_runtime, load_table, mesh_load_lock, native_material, opposing_body_mu,
)


def dry_profile():
    path = Path(__file__).resolve().parents[2] / "config/assets/navy_towel.json"
    deformable = json.loads(path.read_text())["deformable"]
    return deformable["variants"]["dry"], deformable["stiffgipc"]["dry"]
