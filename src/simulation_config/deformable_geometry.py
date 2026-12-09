"""CPU-side validation and pose estimates for volumetric scene assets."""
import math

import numpy as np

from .glb_geometry import rotation_matrix


PHYSX_BODY_FIELDS = {'linear_damping', 'max_linear_velocity', 'max_depenetration_velocity',
                     'settling_damping', 'settling_threshold', 'sleep_threshold', 'self_collision_filter_distance'}
PHYSX_SURFACE_FIELDS = {'collision_pair_update_frequency', 'collision_iteration_multiplier'}
PHYSX_MATERIAL_FIELDS = {'bend_damping', 'elasticity_damping'}
VBD_MATERIAL_FIELDS = {'tri_kd', 'edge_kd'}
VBD_PAIR_FRICTIONS = {'vbd_support_friction', 'vbd_pad_friction'}
VBD_PAD_FIELDS = VBD_PAIR_FRICTIONS | {
    'vbd_support_contact_ke', 'vbd_support_contact_kd', 'vbd_pad_contact_ke', 'vbd_pad_contact_kd',
    'vbd_soft_contact_gap_m',
}
VBD_POSITIVE_FIELDS = {
    'vbd_particle_radius_m', 'vbd_support_contact_ke', 'vbd_pad_contact_ke', 'vbd_soft_contact_gap_m',
    'vbd_soft_contact_ke', 'vbd_friction_epsilon', 'vbd_self_contact_radius_m', 'vbd_self_contact_margin_m',
}
VOLUME_NEWTON_FIELDS = {'k_damp', 'substeps', 'soft_contact_ke', 'soft_contact_kd', 'vbd_friction_epsilon'}


def vbd_self_contact_distances(material):
    radius = material.get('vbd_self_contact_radius_m', material['thickness_m'])
    margin = material.get('vbd_self_contact_margin_m', max(radius, material['contact_offset_m']))
    return radius, margin


def vbd_shape_friction(pair_mu, soft_mu):
    """Invert the geometric mean used by SolverVBD's body-particle contacts."""
    limit = float(np.finfo(np.float32).max)
    if not 0 < soft_mu <= limit or np.float32(soft_mu) == 0:
        raise ValueError('VBD pair friction requires positive soft contact friction in the Newton material range')
    # Warp multiplies two float32 coefficients before taking the square root.
    if not 0 <= pair_mu <= math.sqrt(limit):
        raise ValueError('VBD pair friction is outside the Newton material range')
    product = pair_mu * pair_mu
    shape_mu = product / soft_mu
    if shape_mu > limit or (pair_mu > 0 and (np.float32(product) == 0 or np.float32(shape_mu) == 0)):
        raise ValueError('VBD pair friction is outside the Newton material range')
    return shape_mu


def validate_stiffgipc_profile(values):
    positive = {'dt', 'cloth_young_modulus', 'bend_young_modulus', 'absolute_dhat',
                'pcg_tol', 'newton_tol', 'cloth_cloth_mu', 'semi_implicit_beta_tol'}
    non_negative = {'poisson_rate', 'strain_rate', 'cloth_pad_mu', 'cloth_table_mu',
                    'newton_velocity_tol', 'energy_rel_tol', 'absolute_epsv'}
    booleans = {'semi_implicit_enabled', 'friction_anchor'}
    positive_ints = {'semi_implicit_min_iter'}
    fields = positive | non_negative | booleans | positive_ints
    if not isinstance(values, dict) or not fields <= values.keys() <= fields | {'jaw_weld_strength'}:
        raise ValueError('invalid StiffGIPC material fields')
    positive.add('jaw_weld_strength')
    for key, value in values.items():
        if key in booleans:
            if type(value) is not bool:
                raise ValueError(f'invalid StiffGIPC material value: {key}')
        elif key in positive_ints:
            if type(value) is not int or value < 1:
                raise ValueError(f'invalid StiffGIPC material value: {key}')
        elif type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (key in positive and value == 0):
            raise ValueError(f'invalid StiffGIPC material value: {key}')
    if values['poisson_rate'] >= .5:
        raise ValueError('invalid StiffGIPC Poisson ratio')


def validate_stiffgipc_variants(kind, variants, profiles):
    if kind != 'surface' or not isinstance(profiles, dict) or not profiles or profiles.keys() - variants.keys():
        raise ValueError('StiffGIPC profiles require named surface material variants')
    for profile in profiles.values():
        validate_stiffgipc_profile(profile)


def validate_material(kind, values):
    required = {'surface': {'areal_density_kg_m2', 'thickness_m', 'bend_stiffness_pa',
                            'tri_ke_pa', 'tri_ka_pa', 'edge_ke_nm'},
                'volume': {'density_kg_m3'}, 'cable': {'density_kg_m3', 'stretch_pa', 'bend_pa'}}[kind].copy()
    if kind != 'cable':
        required.update({'youngs_modulus_pa','poissons_ratio','friction','contact_offset_m','rest_offset_m',
                         'iterations','self_collision'})
    optional = set()
    if kind == 'surface':
        optional = (PHYSX_BODY_FIELDS | PHYSX_SURFACE_FIELDS | PHYSX_MATERIAL_FIELDS
                    | VBD_MATERIAL_FIELDS | VBD_PAD_FIELDS | VBD_POSITIVE_FIELDS
                    | {'physx_friction', 'physx_contact_offset_m', 'physx_rest_offset_m',
                       'vbd_friction', 'vbd_pad_contact', 'vbd_soft_contact_kd',
                       'vbd_rest_shape_contact_exclusion_radius_m', 'vbd_topological_contact_filter_threshold'})
    elif kind == 'volume':
        optional = VOLUME_NEWTON_FIELDS
    if not isinstance(values, dict) or required - values.keys() or values.keys() - required - optional:
        raise ValueError(f'invalid {kind} material fields')
    if 'vbd_pad_contact' in values and type(values['vbd_pad_contact']) is not bool:
        raise ValueError('vbd_pad_contact must be a boolean')
    for key in values.keys() - {'self_collision', 'vbd_pad_contact'}:
        if type(values[key]) not in (int, float) or not math.isfinite(values[key]) or values[key] < 0:
            raise ValueError(f'invalid material value: {key}')
    for key in required & {'density_kg_m3','thickness_m','areal_density_kg_m2','youngs_modulus_pa'}:
        if values[key] == 0:
            raise ValueError(f'{key} must be positive')
    if kind == 'volume':
        if 'substeps' in values and (type(values['substeps']) is not int or values['substeps'] < 1):
            raise ValueError('substeps must be a positive integer')
        if 'soft_contact_ke' in values and values['soft_contact_ke'] <= 0:
            raise ValueError('soft_contact_ke must be positive')
        if 'vbd_friction_epsilon' in values and values['vbd_friction_epsilon'] <= 0:
            raise ValueError('vbd_friction_epsilon must be positive')
    if kind != 'cable' and (values['poissons_ratio'] >= .5 or values['rest_offset_m'] >= values['contact_offset_m']
            or type(values['iterations']) != int or values['iterations'] < 1 or type(values['self_collision']) != bool):
        raise ValueError('invalid material offsets, Poisson ratio, iterations or self-collision')
    if kind == 'surface':
        if values.get('physx_rest_offset_m', values['rest_offset_m']) >= values.get('physx_contact_offset_m', values['contact_offset_m']):
            raise ValueError('PhysX rest offset must be smaller than contact offset')
        rest = values.get('physx_rest_offset_m', values['rest_offset_m'])
        if 'self_collision_filter_distance' in values and values['self_collision_filter_distance'] < 2 * rest:
            raise ValueError('self_collision_filter_distance must be at least twice the PhysX rest offset')
        for key, minimum, maximum in (('collision_pair_update_frequency', 0, values['iterations']),
                                      ('collision_iteration_multiplier', 1, max(1, values['iterations'] // 2))):
            if key in values and (type(values[key]) is not int or not minimum <= values[key] <= maximum):
                raise ValueError(f'{key} must be an integer in [{minimum},{maximum}]')
        for key in VBD_POSITIVE_FIELDS & values.keys():
            if values[key] == 0:
                raise ValueError(f'{key} must be positive')
        pad_fields = VBD_PAD_FIELDS & values.keys()
        if pad_fields and not values.get('vbd_pad_contact'):
            raise ValueError(f'VBD pad contacts are required for {", ".join(sorted(pad_fields))}')
        if ('vbd_topological_contact_filter_threshold' in values
                and type(values['vbd_topological_contact_filter_threshold']) is not int):
            raise ValueError('vbd_topological_contact_filter_threshold must be an integer')
        if 'vbd_self_contact_radius_m' in values or 'vbd_self_contact_margin_m' in values:
            radius, margin = vbd_self_contact_distances(values)
            if margin < radius:
                raise ValueError('vbd_self_contact_margin_m must be at least the effective self-contact radius')
        for key in VBD_PAIR_FRICTIONS & values.keys():
            vbd_shape_friction(values[key], values.get('vbd_friction', values['friction']))


def tetrahedral_volume(points, indices):
    """Reject disconnected/degenerate cooked cores before creating a soft body."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    points, tets = np.asarray(points), np.asarray(indices).reshape(-1, 4)
    if (len(points) < 4 or not len(tets) or not np.isfinite(points).all()
            or tets.min() < 0 or tets.max() >= len(points)):
        raise ValueError('deformable tetrahedral cooking produced invalid geometry')
    edges = (points[tets[:, 1:]] - points[tets[:, :1]])
    volumes = np.linalg.det(edges) / 6
    if np.any(volumes < 1e-15):
        raise ValueError('deformable tetrahedral core contains inverted or degenerate elements')
    rows = np.repeat(tets[:, 0], 3)
    cols = tets[:, 1:].ravel()
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(points), len(points)))
    if connected_components(graph, directed=False, return_labels=False) != 1:
        raise ValueError('deformable tetrahedral core is disconnected')
    return float(volumes.sum())


def fit_deformable_pose(rest_world, current_world, initial_pose):
    """Best-fit material frame plus nonrigid RMS residual, never a rigid-body state."""
    from scipy.spatial.transform import Rotation
    rest, current = np.asarray(rest_world), np.asarray(current_world)
    center, moved = rest.mean(0), current.mean(0)
    u, _, vt = np.linalg.svd((rest - center).T @ (current - moved))
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(vt.T @ u.T)
    delta = vt.T @ correction @ u.T
    origin = moved + delta @ (np.asarray(initial_pose[:3]) - center)
    x, y, z, w = Rotation.from_matrix(delta @ rotation_matrix(initial_pose[3:])).as_quat()
    residual = current - ((rest - center) @ delta.T + moved)
    return [*origin, w, x, y, z], float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))
