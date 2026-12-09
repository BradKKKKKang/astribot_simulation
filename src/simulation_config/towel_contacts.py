"""S1 pad proxies and one-way cloth contact for Newton evaluations."""

S1_PADS = tuple(f'astribot_gripper_{arm}_Link_{pad}' for arm in ('left', 'right') for pad in ('L11', 'R11'))


def full_pad_contacts(model, *, support_contact_ke=None, support_contact_kd=None, pad_contact_ke=None,
                      pad_contact_kd=None, support_friction=None, pad_friction=None, soft_contact_gap=0.004):
    import newton
    import numpy as np
    import warp as wp
    from newton._src.sim.collide import (
        _build_soft_edge_rigid_contact_pairs, _build_soft_face_rigid_contact_pairs, _full_surface_capable_shape_mask,
    )
    from .deformable_geometry import vbd_shape_friction
    labels = model.shape_label
    panels = [i for i, label in enumerate(labels) if '/Supports/panel_' in label]
    if not panels and any(value is not None for value in (support_contact_ke, support_contact_kd, support_friction)):
        raise ValueError('VBD support material requires a cooked tabletop panel')
    pads = np.array([label.endswith('/NewtonCollision') and label.split('/')[-2] in S1_PADS for label in labels])
    found = [label.split('/')[-2] for label, keep in zip(labels, pads) if keep]
    world_count = getattr(model, 'world_count', 1)
    vertex_pairs = model.particle_count * model.shape_count
    pad_worlds = np.zeros(len(found), dtype=int)
    if world_count > 1:
        shape_world = model.shape_world.numpy()
        particle_world = model.particle_world.numpy()
        pad_worlds = shape_world[pads]
        # A global particle can hit every shape. Each local particle can hit
        # shapes in its own world and global shapes such as the ground plane.
        global_shapes = int(np.count_nonzero(shape_world < 0))
        vertex_pairs = int(np.count_nonzero(particle_world < 0)) * model.shape_count
        for world in range(world_count):
            vertex_pairs += int(np.count_nonzero(particle_world == world)) * (
                int(np.count_nonzero(shape_world == world)) + global_shapes)
    expected = [(world, pad) for world in range(world_count) for pad in sorted(S1_PADS)]
    if sorted(zip(pad_worlds, found)) != expected or not _full_surface_capable_shape_mask(model)[pads].all():
        raise ValueError(f'Expected one SDF collider per S1 fingertip in each world, found {found}')
    for name, support, pad in (('shape_material_ke', support_contact_ke, pad_contact_ke),
                               ('shape_material_kd', support_contact_kd, pad_contact_kd)):
        if support is None and pad is None:
            continue
        material = getattr(model, name)
        values = material.numpy()
        if support is not None:
            values[panels] = support
        if pad is not None:
            values[pads] = pad
        material.assign(values)
    if support_friction is not None or pad_friction is not None:
        friction = model.shape_material_mu.numpy()
        if support_friction is not None:
            friction[panels] = vbd_shape_friction(support_friction, model.soft_contact_mu)
        if pad_friction is not None:
            friction[pads] = vbd_shape_friction(pad_friction, model.soft_contact_mu)
        model.shape_material_mu.assign(friction)
    edges = _build_soft_edge_rigid_contact_pairs(model, pads)
    faces = _build_soft_face_rigid_contact_pairs(model, pads)
    # Construct only pad SDF pairs. The panel and other rigid meshes use the ordinary
    # closest-point query and do not need an SDF. MJWarp owns all rigid-rigid pairs.
    pipeline = newton.CollisionPipeline(model, broad_phase='explicit',
        shape_pairs_filtered=wp.empty(0, dtype=wp.vec2i, device=model.device),
        soft_contact_gap=soft_contact_gap,
        soft_contact_max=int(vertex_pairs + len(edges) + len(faces)))
    pipeline.soft_edge_rigid_pairs = edges
    pipeline.soft_face_rigid_pairs = faces
    pipeline.enable_rigid_soft_full_surface_contact = True
    return pipeline
