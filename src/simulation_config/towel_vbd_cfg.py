"""Pre-Kit configuration for the towel VBD solver."""
from isaaclab.utils import configclass
from isaaclab_newton.physics import VBDSolverCfg


@configclass
class PadVBDSolverCfg(VBDSolverCfg):
    """Expose Newton's friction regularization and select the one-way pad manager by default."""

    class_type: str = 'src.simulation_config.towel_vbd:NewtonPadVBDManager'
    friction_epsilon: float = 0.01
