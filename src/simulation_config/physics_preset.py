"""Select the same engine for AppLauncher, the simulation context and USD layers."""
from .asset_catalog import PRESETS


def particle_contacts(view, cable_paths=()):
    """MJWarp owns rigid pairs. VBD owns particle and cable contacts."""
    import newton
    import numpy as np
    import warp as wp
    pairs = np.empty((0, 2), np.int32)
    if cable_paths:
        bodies = list(view.body_label)
        prefixes = tuple(path + '/' for path in cable_paths)
        is_cable = np.array([body >= 0 and (bodies[body] in cable_paths or bodies[body].startswith(prefixes))
                             for body in view.shape_body.numpy()])
        candidates = view.shape_contact_pairs.numpy().reshape(-1, 2)
        pairs = candidates[is_cable[candidates].any(axis=1)]
    return newton.CollisionPipeline(view, broad_phase='explicit',
        shape_pairs_filtered=wp.array(pairs, dtype=wp.vec2i, device=view.device))


def cable_contacts(view):
    from isaaclab.sim import SimulationContext
    entries = SimulationContext.instance().cfg.physics.solver_cfg.entries
    cables = next(entry.bodies for entry in entries if entry.name == 'soft')
    return particle_contacts(view, tuple(cables))


def cable_scene_gravity(robot):
    """Evaluate S1 gravity on the rigid solver's articulation when the scene contains rod joints."""
    import newton
    import torch
    import warp as wp
    from isaaclab_newton.physics import NewtonManager
    coupled = NewtonManager._solver
    model = coupled.view('rigid')
    # The coupled ModelView inherits this flag from the complete scene even
    # though its own joint arrays contain only MJWarp's rigid joints.
    model._has_rod_joints = bool((model.joint_type.numpy() == newton.JointType.ROD).any())
    starts = model.joint_qd_start.numpy()
    dofs = {label.rsplit('/', 1)[-1]: starts[i] for i, label in enumerate(model.joint_label)}
    indices = torch.tensor([int(dofs[name]) for name in robot.joint_names], device=model.device.alias)
    forces = wp.zeros(model.joint_dof_count, dtype=wp.float32, device=model.device)

    def read():
        state = coupled.entry_state('rigid')
        newton.eval_inverse_dynamics_passive(model, state, gravity_force=forces)
        return wp.to_torch(forces)[indices].unsqueeze(0)

    return read


def physics_config(preset, specs, robot=True):
    if preset not in PRESETS:
        raise ValueError(f'unknown physics preset {preset}')
    for spec in specs:
        a = spec['asset']
        if a['kind'] == 'cable' and preset == 'physx_xpbd':
            raise ValueError(f"{a['name']}: CableObject requires newton_vbd")
        if a['preset'] != preset:
            raise ValueError(f"{a['name']}: layer was built for {a['preset']}, requested {preset}")
    if preset == 'physx_xpbd':
        from isaaclab_physx.physics import PhysxCfg
        return PhysxCfg()
    from isaaclab_newton.physics import NewtonCfg, VBDSolverCfg, MJWarpSolverCfg
    flexible = [s for s in specs if s['asset']['kind'] != 'none']
    materials = [s['asset']['material_config'] for s in flexible]
    surfaces = [s['asset']['material_config'] for s in flexible if s['asset']['kind'] == 'surface']
    distances = [m['thickness_m'] for m in surfaces if m['self_collision']]
    if preset == 'newton_agipc' and flexible:
        from src.agipc.config import AGIPCSolverCfg
        if any(spec['asset']['kind'] != 'surface' for spec in flexible):
            raise ValueError('Newton AGIPC currently supports triangular cloth surfaces')
        solver = AGIPCSolverCfg(self_contact=any(m.get('self_collision') for m in surfaces))
    else:
        solver = VBDSolverCfg(iterations=max([16, *(m.get('iterations', 0) for m in materials)]),
                              rigid_body_particle_contact_buffer_size=2048,
                              particle_self_contact_radius=max(distances, default=.005),
                              particle_self_contact_margin=max([*distances, *(m['contact_offset_m'] for m in surfaces)], default=.005),
                              particle_enable_self_contact=any(m.get('self_collision') for m in materials))
    dynamic_rigid = any(s['asset']['kind'] == 'none' and s['asset'].get('physics', {}).get('body_type') == 'dynamic'
                        for s in specs)
    use_rigid_solver = robot or (preset == 'newton_agipc' and dynamic_rigid)
    if use_rigid_solver and flexible:
        from isaaclab_contrib.coupling import CouplerEntryCfg, CouplerProxyCfg, CouplerProxyMappingCfg
        path = '/World/envs/env_0/'
        rigid = ([path + 'Robot'] if robot else []) + [path + s['name'] for s in specs if s['asset']['kind'] == 'none']
        cables = [path + s['name'] for s in flexible if s['asset']['kind'] == 'cable']
        proxy = CouplerProxyMappingCfg(source='rigid', destination='soft', bodies=rigid)
        proxy.collision_pipeline = cable_contacts if cables else particle_contacts
        if preset == 'newton_agipc':
            proxy.mode = 'staggered'
            proxy.collision_pipeline = None
        solver = CouplerProxyCfg(entries=[
            CouplerEntryCfg(name='rigid', solver_cfg=MJWarpSolverCfg(integrator='implicitfast'),
                            bodies=rigid),
            CouplerEntryCfg(name='soft', solver_cfg=solver, bodies=cables, all_particles=True, include_static_shapes=True)],
            proxies=[proxy])
    elif use_rigid_solver:
        solver = MJWarpSolverCfg(integrator='implicitfast')
    from isaaclab_newton.physics.newton_manager_cfg import NewtonSoftContactCfg
    friction = [m['friction'] for m in materials if 'friction' in m]
    # Newton exposes a single particle friction coefficient on the model.
    contact = NewtonSoftContactCfg(soft_contact_mu=min(friction)) if friction else None
    return NewtonCfg(solver_cfg=solver, soft_contact_cfg=contact, num_substeps=1, use_cuda_graph=False)


def spawn_newton_s1(prim_path, cfg, translation=None, orientation=None, **kwargs):
    from pxr import Usd
    from isaaclab.sim.spawners.from_files import spawn_from_usd
    prim = spawn_from_usd(prim_path, cfg, translation, orientation, **kwargs)
    prim.GetReferences().AddReference(cfg.newton_collision_layer, position=Usd.ListPositionFrontOfPrependList)
    return prim
