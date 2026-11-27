"""Isaac Lab configuration for Newton's triangular AGIPC solver."""

from isaaclab.utils import configclass
from isaaclab_newton.physics.newton_manager_cfg import NewtonSolverCfg


@configclass
class AGIPCSolverCfg(NewtonSolverCfg):
    class_type: str = f"{__package__}.manager:AGIPCManager"
    activation_distance: float = 0.002
    barrier_stiffness: float = 3000.0
    strain_threshold: float = 5e-5
    velocity_tolerance: float = 0.002
    max_iterations: int = 30
    self_contact: bool = True
