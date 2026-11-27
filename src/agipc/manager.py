"""Isaac Lab manager for single and coupled Newton cloth solves."""

from isaaclab_newton.physics.newton_manager import NewtonManager


class AGIPCManager(NewtonManager):
    @classmethod
    def _create_solver(cls, model, solver_cfg):
        from .solver import SolverAGIPC

        return SolverAGIPC(model, **cls._filter_solver_kwargs(SolverAGIPC, solver_cfg))

    @classmethod
    def _build_solver(cls, model, solver_cfg):
        NewtonManager._solver = cls._create_solver(model, solver_cfg)
        NewtonManager._use_single_state = False
        NewtonManager._needs_collision_pipeline = False
        NewtonManager._supports_rigid_body_force_input = False
