"""Select the same engine for AppLauncher, the simulation context and USD layers."""
import re

from .asset_catalog import PRESETS


def particle_contacts(view, cable_paths=()):
    """MJWarp owns rigid pairs. VBD owns particle and cable contacts."""
    import newton
    import numpy as np
    import warp as wp
    pairs = np.empty((0, 2), np.int32)
    if cable_paths:
        bodies = list(view.body_label)
        cable = re.compile('(?:' + '|'.join(cable_paths) + ')(?:/.*)?')
        is_cable = np.array([body >= 0 and bool(cable.fullmatch(bodies[body]))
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
    dofs = [{} for _ in range(model.world_count)]
    for i, (world, label) in enumerate(zip(model.joint_world.numpy(), model.joint_label)):
        if world >= 0 and '/Robot/' in label:
            dofs[world][label.rsplit('/', 1)[-1]] = int(starts[i])
    indices = torch.tensor([[world[name] for name in robot.joint_names] for world in dofs],
                           device=model.device.alias)
    forces = wp.zeros(model.joint_dof_count, dtype=wp.float32, device=model.device)

    def read():
        state = coupled.entry_state('rigid')
        newton.eval_inverse_dynamics_passive(model, state, gravity_force=forces)
        return wp.to_torch(forces)[indices]

    return read


def _mjwarp_solver(specs):
    from isaaclab_newton.physics import MJWarpSolverCfg
    has_complex_collision = any(
        s['asset']['kind'] == 'none'
        and s['asset'].get('physics', {}).get('collision') in ('sdf', 'convex_decomposition', 'custom_parts', 'articulation')
        for s in specs)
    return MJWarpSolverCfg(integrator='implicit', use_mujoco_contacts=False,
                           cone='elliptic', impratio=10.0, iterations=40, ls_iterations=40,
                           njmax=4096 if has_complex_collision else 2048,
                           nconmax=1024 if has_complex_collision else 512)


def _shared_vbd_value(materials, field, default=None):
    values = {m[field] for m in materials if field in m}
    if len(values) > 1:
        raise ValueError(f'Conflicting {field} across materials sharing a VBD solver')
    return next(iter(values), default)


def _vbd_solver_cfg(materials, surfaces, one_way_vbd, *, default_friction_epsilon=None):
    from isaaclab_newton.physics import VBDSolverCfg
    from .deformable_geometry import vbd_self_contact_distances

    distances = [vbd_self_contact_distances(m) for m in surfaces if m['self_collision']]
    options = {}
    for field, parameter in (
        ('vbd_rest_shape_contact_exclusion_radius_m', 'particle_rest_shape_contact_exclusion_radius'),
        ('vbd_topological_contact_filter_threshold', 'particle_topological_contact_filter_threshold'),
    ):
        values = [m[field] for m in surfaces if field in m]
        if values:
            options[parameter] = max(values)
    solver_type = VBDSolverCfg
    epsilon = _shared_vbd_value(materials, 'vbd_friction_epsilon', default_friction_epsilon)
    if one_way_vbd or epsilon is not None:
        from .towel_vbd_cfg import PadVBDSolverCfg
        solver_type = PadVBDSolverCfg
        if epsilon is not None:
            options['friction_epsilon'] = epsilon
        if not one_way_vbd:
            options['class_type'] = VBDSolverCfg().class_type
    return solver_type(iterations=max([16, *(m.get('iterations', 0) for m in materials)]),
                       rigid_body_particle_contact_buffer_size=32768,
                       particle_self_contact_radius=max((radius for radius, _ in distances), default=.005),
                       particle_self_contact_margin=max((margin for _, margin in distances), default=.005),
                       particle_enable_self_contact=any(m.get('self_collision') for m in materials),
                       **options)


def physics_config(preset, specs, robot=True):
    if preset not in PRESETS:
        raise ValueError(f'unknown physics preset {preset}')
    for spec in specs:
        selected = spec['asset'].get('preset')
        if selected != preset:
            raise ValueError(f"asset preset {selected!r} does not match requested preset {preset!r} for {spec.get('name')}")
    from isaaclab_newton.physics import NewtonCfg, NewtonCollisionPipelineCfg
    flexible = [s for s in specs if s['asset']['kind'] != 'none']
    materials = [s['asset']['material_config'] for s in flexible]
    surfaces = [s['asset']['material_config'] for s in flexible if s['asset']['kind'] == 'surface']
    volumes = [s['asset']['material_config'] for s in flexible if s['asset']['kind'] == 'volume']
    vbd_preset = preset in ('newton', 'newton_vbd')
    pad_vbd = robot and vbd_preset and any(m.get('vbd_pad_contact') for m in surfaces)
    volume_vbd = robot and vbd_preset and bool(volumes) and not surfaces
    one_way_vbd = pad_vbd or volume_vbd
    soft_substeps = max((m.get('substeps', 1) for m in volumes), default=1) if vbd_preset else 1
    stiff = preset == 'newton_stiffgipc' and bool(flexible)
    if stiff:
        from src.stiffgipc.config import scene_solver
        if len(flexible) != 1 or len(surfaces) != 1 or not robot:
            raise ValueError('StiffGIPC requires one triangular surface and the S1 robot')
        solver = scene_solver(flexible[0], specs)
    elif preset == 'newton_agipc' and flexible:
        from src.agipc.config import AGIPCSolverCfg
        if any(spec['asset']['kind'] != 'surface' for spec in flexible):
            raise ValueError('Newton AGIPC currently supports triangular cloth surfaces')
        solver = AGIPCSolverCfg(self_contact=any(m.get('self_collision') for m in surfaces))
    else:
        solver = _vbd_solver_cfg(materials, surfaces, one_way_vbd,
                                 default_friction_epsilon=0.002 if volume_vbd else None)
    dynamic_rigid = any(s['asset']['kind'] == 'none' and s['asset'].get('physics', {}).get('body_type') in ('dynamic', 'articulation')
                        for s in specs)
    use_rigid_solver = robot or (preset == 'newton_agipc' and dynamic_rigid)
    if use_rigid_solver and flexible:
        from isaaclab_contrib.coupling import CouplerEntryCfg, CouplerProxyCfg, CouplerProxyMappingCfg
        path = '/World/envs/env_[^/]+/'
        rigid_objects = [path + s['name'] for s in specs if s['asset']['kind'] == 'none']
        rigid = ([path + 'Robot'] if robot else []) + rigid_objects
        cables = [path + s['name'] for s in flexible if s['asset']['kind'] == 'cable']
        proxy = CouplerProxyMappingCfg(source='rigid', destination='soft', bodies=rigid)
        proxy.collision_pipeline = cable_contacts if cables else particle_contacts
        if surfaces or volume_vbd:
            proxy.proxy_relaxation = 0.
            proxy.mass_scale = 64.
        if stiff or pad_vbd:
            from .towel_contacts import S1_PADS, full_pad_contacts
            proxy.bodies = [path + 'Robot/.*' + name for name in S1_PADS] + rigid_objects
            proxy.collision_pipeline = full_pad_contacts
            if pad_vbd:
                from functools import partial, update_wrapper
                # Each shape on the soft view has one material shared by its cloth contacts.
                overrides = {}
                for field in ('support_contact_ke', 'support_contact_kd', 'pad_contact_ke', 'pad_contact_kd',
                              'support_friction', 'pad_friction', 'soft_contact_gap'):
                    key = 'vbd_soft_contact_gap_m' if field == 'soft_contact_gap' else 'vbd_' + field
                    value = _shared_vbd_value(surfaces, key)
                    if value is not None:
                        overrides[field] = value
                if overrides:
                    # Isaac Lab serializes the callable's import name when inspecting the coupler config.
                    proxy.collision_pipeline = update_wrapper(
                        partial(full_pad_contacts, **overrides), full_pad_contacts)
                if 'support_contact_ke' in overrides:
                    solver.rigid_contact_k_start = overrides['support_contact_ke']
        if preset == 'newton_agipc' or stiff:
            proxy.mode = 'staggered'
            proxy.collision_pipeline = None
        solver = CouplerProxyCfg(entries=[
            # Leave rigid.shapes empty so SolverCoupled exposes both rigid body shapes and
            # static world shapes (/World/ground) without colliding with soft's static ownership.
            CouplerEntryCfg(name='rigid', solver_cfg=_mjwarp_solver(specs),
                            bodies=rigid, include_body_shapes=False, substeps=4 if volume_vbd else 1),
            CouplerEntryCfg(name='soft', solver_cfg=solver, bodies=cables, all_particles=True,
                            include_static_shapes=not (stiff or pad_vbd), substeps=soft_substeps)],
            proxies=[proxy])
        if stiff:
            solver.class_type = 'src.stiffgipc.coupler:NewtonStiffGIPCCouplerManager'
    elif use_rigid_solver:
        solver = _mjwarp_solver(specs)
    from isaaclab_newton.physics.newton_manager_cfg import NewtonSoftContactCfg
    friction_field = 'vbd_friction' if vbd_preset else 'friction'
    friction = [m.get(friction_field, m['friction']) for m in materials if 'friction' in m]
    # Newton exposes a single particle friction coefficient on the model.
    contact = NewtonSoftContactCfg(soft_contact_mu=min(friction)) if friction else None
    if vbd_preset and contact is not None:
        for field, pad_default in (('soft_contact_ke', 6e4), ('soft_contact_kd', .02)):
            default = pad_default if pad_vbd else _shared_vbd_value(volumes, field)
            value = _shared_vbd_value(surfaces, 'vbd_' + field, default)
            if value is not None:
                setattr(contact, field, value)
    collision = NewtonCollisionPipelineCfg(broad_phase='explicit', reduce_contacts=True) if use_rigid_solver else None
    # Warp 1.17.0 cubql triggers illegal memory access in tiled BVH queries on flat high-poly SDFs (purple_plate).
    return NewtonCfg(bvh_constructor_geometry='lbvh', solver_cfg=solver, soft_contact_cfg=contact, collision_cfg=collision,
                     num_substeps=1 if use_rigid_solver else soft_substeps, use_cuda_graph=one_way_vbd)


def spawn_newton_s1(prim_path, cfg, translation=None, orientation=None, **kwargs):
    from pxr import Sdf, Usd
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd_file
    from isaaclab.sim.utils import clone

    @clone
    def spawn(prim_path, cfg, translation, orientation, **kwargs):
        from src.sim_assets_tools.newton_robot import author_s1_gripper_linkage

        prim = spawn_from_usd_file(prim_path, cfg.usd_path, cfg, translation, orientation, **kwargs)
        prim.GetReferences().AddReference(cfg.newton_collision_layer, position=Usd.ListPositionFrontOfPrependList)
        for child in Usd.PrimRange(prim):
            if child.GetName() == 'NewtonCollision' and child.GetParent().GetName().endswith(('_Link_L11', '_Link_R11')):
                child.CreateAttribute('mjc:priority', Sdf.ValueTypeNames.Int,
                                      variability=Sdf.VariabilityUniform).Set(1)
                child.CreateAttribute('mjc:solref', Sdf.ValueTypeNames.Float2,
                                      variability=Sdf.VariabilityUniform).Set((0.015, 1.0))
                child.CreateAttribute('mjc:solimp', Sdf.ValueTypeNames.DoubleArray,
                                      variability=Sdf.VariabilityUniform).Set([0.90, 0.96, 0.001, 0.5, 2.0])
        author_s1_gripper_linkage(prim, overwrite=False)
        return prim

    return spawn(prim_path, cfg, translation, orientation, **kwargs)
