"""Configuration for the prepared right-arm benchmark."""
from isaaclab.utils import configclass
from src.stiffgipc.config import StiffGIPCSolverCfg
from .prepare import FINGERS


@configclass
class StiffGIPCTowelCfg(StiffGIPCSolverCfg):
    class_type: str = "scripts.white_cloth_shake.stiffgipc:StiffGIPCTowelManager"
    profile: dict | None = None
    support_suffix: str = "/TabletopContact"
    pad_names: tuple[str, ...] = FINGERS
