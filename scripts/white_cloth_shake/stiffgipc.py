"""Compatibility entry points for the prepared right-arm navy towel demo."""
from src.stiffgipc.coupler import (
    NewtonStiffGIPCCouplerManager as NewtonStiffTowelCouplerManager,
    _StiffTowelCoupledProxy,
)
from src.stiffgipc.solver import StiffGIPCManager, StiffGIPCTowelSolver
from .prepare import FINGERS
from .stiffgipc_material import dry_profile


class StiffTowel(StiffGIPCTowelSolver):
    def __init__(self, model, material, profile=None):
        super().__init__(model, material, dry_profile()[1] if profile is None else profile, FINGERS, "/TabletopContact")


class StiffGIPCTowelManager(StiffGIPCManager):
    @classmethod
    def _create_solver(cls, model, solver_cfg):
        return StiffTowel(model, solver_cfg.material, solver_cfg.profile)
