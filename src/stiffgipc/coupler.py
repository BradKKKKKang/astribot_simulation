"""Staggered MJWarp to StiffGIPC pose transfer. Only the robot entry can be captured."""
from functools import partial

import warp as wp
from isaaclab_contrib.coupling.coupler import NewtonCouplerManager
from isaaclab_newton.physics import NewtonCollisionPipelineCfg
from isaaclab_newton.physics.newton_manager import NewtonQueries
from newton import CollisionPipeline
from newton.solvers.experimental.coupled import SolverCoupledProxy

from .config import StiffGIPCSolverCfg


def _control_ptrs(control):
    if control is None:
        return ()
    return tuple(
        arr.ptr if arr is not None else 0
        for arr in (control.joint_f, control.joint_target_q, control.joint_target_qd, control.joint_act)
    )


class _StiffTowelCoupledProxy(SolverCoupledProxy):
    """Capture the graph-safe MJWarp robot substeps while keeping native StiffGIPC eager."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._robot_warmed_up = False
        self._robot_graph_key = None
        self._robot_graph = None

    @property
    def robot_cuda_graph_captured(self) -> bool:
        return self._robot_graph is not None

    def _invalidate_robot_graph(self):
        self._robot_warmed_up = False
        self._robot_graph_key = None
        self._robot_graph = None

    def reset(self, state, world_mask=None, flags=None):
        self._invalidate_robot_graph()
        return super().reset(state, world_mask=world_mask, flags=flags)

    def notify_model_changed(self, flags):
        self._invalidate_robot_graph()
        return super().notify_model_changed(flags)

    def _step_entry(self, entry, control, contacts, dt, *, filter_contacts=True, control_callback=None):
        if (
            entry.name not in ("robot", "rigid")
            or not self.model.device.is_cuda
            or contacts is not None
            or control_callback is not None
            or entry.substeps < 2
        ):
            return super()._step_entry(
                entry, control, contacts, dt, filter_contacts=filter_contacts, control_callback=control_callback
            )
        if not self._robot_warmed_up:
            result = super()._step_entry(entry, control, None, dt, filter_contacts=False)
            self._robot_warmed_up = True
            return result
        key = (
            float(dt),
            entry.substeps,
            _control_ptrs(control),
            entry.state_0.body_q.ptr if entry.state_0.body_q is not None else 0,
            entry.state_1.body_q.ptr if entry.state_1.body_q is not None else 0,
            entry.state_tmp.body_q.ptr
            if entry.state_tmp is not None and entry.state_tmp.body_q is not None
            else 0,
        )
        if self._robot_graph is None or self._robot_graph_key != key:
            target = partial(super()._step_entry, entry, control, None, dt, filter_contacts=False)
            self._robot_graph = NewtonQueries.capture_graph(str(self.model.device), target, relaxed=True)
            self._robot_graph_key = key
        wp.capture_launch(self._robot_graph)
        return None


class NewtonStiffGIPCCouplerManager(NewtonCouplerManager):
    @staticmethod
    def _requires_external_contacts(solver_cfg):
        if isinstance(solver_cfg, StiffGIPCSolverCfg):
            return False
        return NewtonCouplerManager._requires_external_contacts(solver_cfg)

    @classmethod
    def _build_proxy_coupled_solver(cls, model, entries, proxy_cfgs, solver_cfg):
        proxies = []
        for proxy_cfg in proxy_cfgs:
            values = vars(proxy_cfg).copy()
            if isinstance(values["collision_pipeline"], NewtonCollisionPipelineCfg):
                collision_cfg = values["collision_pipeline"]
                values["collision_pipeline"] = partial(CollisionPipeline, **collision_cfg.to_pipeline_args())
            proxies.append(SolverCoupledProxy.Proxy(**values))
        coupling_values = cls._filter_solver_kwargs(SolverCoupledProxy.Config, solver_cfg)
        coupling_values["proxies"] = proxies
        coupling = SolverCoupledProxy.Config(**coupling_values)
        return _StiffTowelCoupledProxy(model=model, entries=entries, coupling=coupling)
