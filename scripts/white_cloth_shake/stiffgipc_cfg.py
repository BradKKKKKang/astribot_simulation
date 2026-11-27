"""StiffGIPC material for the single-world dry towel benchmark."""

from dataclasses import MISSING

from isaaclab.utils import configclass
from isaaclab_newton.physics.newton_manager_cfg import NewtonSolverCfg


@configclass
class StiffGIPCTowelCfg(NewtonSolverCfg):
    class_type: str = "scripts.white_cloth_shake.stiffgipc:StiffGIPCTowelManager"
    material: dict = MISSING
    profile: dict | None = None
