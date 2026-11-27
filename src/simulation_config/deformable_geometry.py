"""CPU-side validation and pose estimates for volumetric scene assets."""
import math

import numpy as np

from .glb_geometry import rotation_matrix


def validate_stiffgipc_profile(values):
    positive = {'dt', 'cloth_young_modulus', 'bend_young_modulus', 'absolute_dhat',
                'pcg_tol', 'newton_tol', 'cloth_cloth_mu'}
    fields = positive | {'poisson_rate', 'strain_rate', 'cloth_pad_mu', 'cloth_table_mu'}
    if not isinstance(values, dict) or set(values) != fields:
        raise ValueError('invalid StiffGIPC material fields')
    for key, value in values.items():
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (key in positive and value == 0):
            raise ValueError(f'invalid StiffGIPC material value: {key}')
    if values['poisson_rate'] >= .5:
        raise ValueError('invalid StiffGIPC Poisson ratio')


def validate_material(kind, values):
    required = {'surface': {'areal_density_kg_m2', 'thickness_m', 'bend_stiffness_pa',
                            'tri_ke_pa', 'tri_ka_pa', 'edge_ke_nm'},
                'volume': {'density_kg_m3'}, 'cable': {'density_kg_m3', 'stretch_pa', 'bend_pa'}}[kind].copy()
    if kind != 'cable':
        required.update({'youngs_modulus_pa','poissons_ratio','friction','contact_offset_m','rest_offset_m',
                         'iterations','self_collision'})
    if set(values) != required:
        raise ValueError(f'{kind} material fields differ: {set(values) ^ required}')
    for key in required - {'self_collision'}:
        if type(values[key]) not in (int, float) or not math.isfinite(values[key]) or values[key] < 0:
            raise ValueError(f'invalid material value: {key}')
    for key in required & {'density_kg_m3','thickness_m','areal_density_kg_m2','youngs_modulus_pa'}:
        if values[key] == 0:
            raise ValueError(f'{key} must be positive')
    if kind != 'cable' and (values['poissons_ratio'] >= .5 or values['rest_offset_m'] >= values['contact_offset_m']
            or type(values['iterations']) != int or values['iterations'] < 1 or type(values['self_collision']) != bool):
        raise ValueError('invalid material offsets, Poisson ratio, iterations or self-collision')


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
