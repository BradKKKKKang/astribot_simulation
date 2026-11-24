"""Write physics opinions against an already baked simulation mesh in Isaac Lab 3."""
from pxr import UsdGeom, UsdPhysics, UsdShade

from .usd_geometry import stage_at


def rigid(stage, physics, preset):
    root = stage.GetDefaultPrim()
    collision = stage.GetPrimAtPath('/Asset/Collision')
    UsdPhysics.CollisionAPI.Apply(collision)
    mode = {'convex_hull': 'convexHull', 'triangle_mesh': 'none', 'sdf': 'sdf'}[physics['collision']]
    UsdPhysics.MeshCollisionAPI.Apply(collision).CreateApproximationAttr(mode)
    if mode == 'sdf':
        from pxr import PhysxSchema
        PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(collision).CreateSdfResolutionAttr(256)
    mat = UsdShade.Material.Define(stage, '/Asset/PhysicsMaterial')
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(physics.get('friction', .6))
    api.CreateDynamicFrictionAttr(physics.get('friction', .6))
    api.CreateRestitutionAttr(physics.get('restitution', 0.))
    UsdShade.MaterialBindingAPI.Apply(collision).Bind(mat, materialPurpose='physics')
    supports = root.GetChild('Supports')
    for panel in supports.GetChildren() if supports else []:
        UsdPhysics.CollisionAPI.Apply(panel)
        UsdPhysics.MeshCollisionAPI.Apply(panel).CreateApproximationAttr('convexHull')
        UsdShade.MaterialBindingAPI.Apply(panel).Bind(mat, materialPurpose='physics')
    if physics['body_type'] == 'dynamic':
        UsdPhysics.RigidBodyAPI.Apply(root).CreateRigidBodyEnabledAttr(True)
        UsdPhysics.MassAPI.Apply(root).CreateMassAttr(physics['mass'])
    elif physics['body_type'] == 'kinematic' or preset == 'newton_vbd':
        # A fixed body can be shared with the particle solver as a kinematic
        # proxy. Anonymous static shapes cannot be selected by a coupler mapping.
        UsdPhysics.RigidBodyAPI.Apply(root).CreateKinematicEnabledAttr(True)


def write_physics(path, geometry, kind, preset, phys):
    import isaaclab.sim as sim
    from isaaclab.sim.spawners.materials.physics_materials import spawn_deformable_body_material
    stage = stage_at(path)
    root = stage.GetDefaultPrim()
    root.GetReferences().AddReference('./' + geometry.name)
    if kind == 'none':
        rigid(stage, phys, preset)
    else:
        v = phys
        simulation = stage.GetPrimAtPath('/Asset/Simulation')
        visual = stage.GetPrimAtPath('/Asset/Visual')
        UsdPhysics.CollisionAPI.Apply(simulation)
        if kind == 'cable':
            from isaaclab.sim.schemas.schemas import define_deformable_curve_properties
            from isaaclab.sim.spawners.materials import CableMaterialCfg
            define_deformable_curve_properties(str(simulation.GetPath()), stage)
            UsdGeom.Imageable(simulation).CreatePurposeAttr('default')
            visual.SetActive(False)
            material = CableMaterialCfg(thickness=UsdGeom.BasisCurves(simulation).GetWidthsAttr().Get()[0],
                density=v['density_kg_m3'], stretch_stiffness=v['stretch_pa'], bend_stiffness=v['bend_pa'])
        else:
            physx = preset == 'physx_xpbd'
            fragments = []
            if physx:
                from isaaclab_physx.physics import PhysxManager
                from isaaclab_physx.sim.schemas import PhysxDeformableBodyCfg, PhysxCollisionCfg
                from isaaclab_physx.sim.spawners.materials import (
                    PhysxSurfaceDeformableBodyMaterialCfg, PhysxDeformableBodyMaterialCfg)
                PhysxManager.setup_deformable_body(root, kind, simulation, visual)
                fragments = [PhysxDeformableBodyCfg(self_collision=v['self_collision'],
                             solver_position_iteration_count=v['iterations'])]
                density = v['areal_density_kg_m2'] / v['thickness_m'] if kind == 'surface' else v['density_kg_m3']
                common = dict(density=density, youngs_modulus=v['youngs_modulus_pa'],
                              poissons_ratio=v['poissons_ratio'], static_friction=v['friction'],
                              dynamic_friction=v['friction'])
                if kind == 'surface':
                    material = PhysxSurfaceDeformableBodyMaterialCfg(**common, surface_thickness=v['thickness_m'],
                                                                    surface_bend_stiffness=v['bend_stiffness_pa'])
                else:
                    material = PhysxDeformableBodyMaterialCfg(**common)
                offset = PhysxCollisionCfg(contact_offset=v['contact_offset_m'], rest_offset=v['rest_offset_m'])
                if not offset.func(offset, str(simulation.GetPath()), stage):
                    raise ValueError('could not apply PhysX collision offsets')
            else:
                from isaaclab_newton.sim.spawners.materials import (
                    NewtonSurfaceDeformableBodyMaterialCfg, NewtonDeformableBodyMaterialCfg)
                appearance = root.GetChild('SurfaceAppearance')
                if appearance:
                    visual.SetActive(False)
                    appearance.SetActive(True)
                root.AddAppliedSchema('PhysicsDeformableBodyAPI')
                simulation.AddAppliedSchema(f'Physics{kind.title()}DeformableSimAPI')
                if kind == 'surface':
                    material = NewtonSurfaceDeformableBodyMaterialCfg(density=v['areal_density_kg_m2'],
                        particle_radius=v['contact_offset_m'], tri_ke=v['tri_ke_pa'], tri_ka=v['tri_ka_pa'],
                        edge_ke=v['edge_ke_nm'])
                else:
                    e, nu = v['youngs_modulus_pa'], v['poissons_ratio']
                    material = NewtonDeformableBodyMaterialCfg(density=v['density_kg_m3'],
                        particle_radius=v['contact_offset_m'], k_mu=e/(2*(1+nu)), k_lambda=e*nu/((1+nu)*(1-2*nu)))
            # Seed the native anchor first. The family slot can now apply properties
            # without copying visual topology or tetrahedralizing the source again.
            cfg = sim.UsdFileCfg(usd_path=str(geometry), **{kind + '_deformable_props': fragments})
            from isaaclab.sim.spawners.utils import resolve_deformable_slot
            family, targets = resolve_deformable_slot(cfg)
            writer = getattr(sim, f'apply_{family}_deformable_properties')
            if not writer('/Asset', targets[''], stage=stage):
                raise ValueError(f'could not apply {family} schema')
        with sim.use_stage(stage):
            mat = UsdShade.Material(spawn_deformable_body_material('/Asset/PhysicsMaterial', material))
        if preset == 'newton_vbd' and 'friction' in v:
            coefficients = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
            coefficients.CreateStaticFrictionAttr(v['friction'])
            coefficients.CreateDynamicFrictionAttr(v['friction'])
        for prim in (root, simulation):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, materialPurpose='physics')
    stage.GetRootLayer().Save()
