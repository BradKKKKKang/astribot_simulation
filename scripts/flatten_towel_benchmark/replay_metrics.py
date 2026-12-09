"""Metrics for one time-aligned managed towel replay."""
import json

import cv2
import numpy as np
from src.simulation_config.glb_geometry import rotation_matrix

from scripts.joint_align.real_eval_trial import SLICES
from scripts.joint_align.score_real_eval_trial import verify_physics_trace

# Seconds in ep00, identified from the native head-camera sequence.
PHASES = {'reset_approach': (0, 1.5), 'grasp_lift': (1.5, 21),
          'laydown_regrasp': (21, 31), 'two_hand_spread': (31, 35.5), 'laydown_flat': (35.5, 55.01)}
KEYS = (0, 220, 400, 1500, 2200, 3200, 3600, 5200)


def phase(step):
    return next(name for name, (a, b) in PHASES.items() if a <= step / 100 < b)


def footprint(points, faces, table_height):
    xy = np.ascontiguousarray(points[:, :2], dtype=np.float32)
    span = sorted(cv2.minAreaRect(xy)[1])
    pixels = np.rint((xy - xy.min(0)) * 1000).astype('int32')
    canvas = np.zeros(tuple(pixels.max(0)[::-1] + 1), 'uint8')
    for tri in pixels[faces]:
        cv2.fillConvexPoly(canvas, tri, 1)
    return {'area_m2': float(canvas.sum() * 1e-6), 'span_m': span,
            'max_height_above_table_m': float(points[:, 2].max() - table_height)}


def tracking(trial, real, directory):
    measured = real['position']
    commands = real['command']
    with np.load(trial / 'result.npz') as sim:
        feedback = sim['position']
        if feedback.shape != measured.shape or not np.array_equal(sim['command'], commands[:, 3:]):
            raise ValueError(f'Incomplete trajectory or SDK command mismatch in {trial}')
        digest = verify_physics_trace(trial, sim)
        error = (feedback - measured)[1:]
    angular = np.r_[3:14, 15:22, 23:25]
    rmse = lambda e: float(np.sqrt(np.mean(e ** 2)))
    episode, = directory.parent.glob('episode-*.json')
    report = json.loads(episode.read_text())
    with (directory / 'steps.jsonl').open() as stream:
        metadata = json.loads(next(stream))
    sections = metadata['resolved_config']['sections']
    placement = sections['scene']['objects']['towel']['placement']
    if report['config_fingerprint'] != (trial / 'fingerprint').read_text().strip():
        raise ValueError(f'Managed report fingerprint mismatch in {trial}')
    n = len(error)
    if report['steps'] != n or report['terminal']['reason'] != 'timeout' or report['demo']['error']:
        raise ValueError(f'Invalid managed recording: {episode}')
    return {'steps': n, 'command_sha256': digest, 'config_fingerprint': report['config_fingerprint'],
            'runtime': sections['runtime']['simulation'], 'initial_nodal_sha256': placement['initial_nodal_state']['sha256'],
            'initial_clearance_m': placement['clearance'],
            'angular_rmse_rad': rmse(error[:, angular]), 'gripper_rmse_pp': rmse(error[:, [14, 22]]),
            'sim_to_setpoint_rmse': {'angular_rad': rmse((feedback[1:] - commands)[:, angular]),
                                     'gripper_pp': rmse((feedback[1:] - commands)[:, [14, 22]])},
            'real_to_setpoint_rmse': {'angular_rad': rmse((measured[1:] - commands)[:, angular]),
                                      'gripper_pp': rmse((measured[1:] - commands)[:, [14, 22]])},
            'fixed_chassis_xy_rmse_m': rmse(error[:, :2]), 'fixed_chassis_yaw_rmse_rad': rmse(error[:, 2]),
            'group_rmse': {key: rmse(error[:, sl]) for key, sl in SLICES.items() if key != 'chassis'},
            'wall_s': report['wall_time_s'], 'wall_ms_per_step': report['wall_time_s'] * 1000 / n}


def health(directory, steps, flat_steps, table, real_spread=()):
    meta = json.loads((directory / 'towel.json').read_text())
    xyz = np.memmap(directory / 'vertices.f32', mode='r', dtype='<f4').reshape(steps + 1, *meta['shape'])
    center = np.asarray(table['world_top_center_m'])
    axes = rotation_matrix(table['quaternion_wxyz'])
    half = np.asarray(table['panel_size_m']) / 2
    table_height = center[2]
    with np.load(directory / 'topology.npz') as mesh:
        faces, rest = mesh['faces'], mesh['rest']
    edges = np.unique(np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
    lengths = np.linalg.norm(rest[edges[:, 0]] - rest[edges[:, 1]], axis=1)
    # The same material centerline between the two crests as the Stage 2 grasp test.
    x = rest[np.argmin(np.abs(rest[:, 0])), 0]
    line = np.flatnonzero(np.isclose(rest[:, 0], x, atol=1e-6) & (np.abs(rest[:, 1]) <= .194))
    line = line[np.argsort(rest[line, 1])]
    arc = np.linalg.norm(np.diff(xyz[:, line], axis=1), axis=2).sum(axis=1)
    jitter, margins, supported_bottom = [], [], []
    for i in range(0, steps + 1, 80):
        local = (xyz[i:i+80] - center) @ axes
        vertex_margin = np.min(half - np.abs(local[..., :2]), axis=2)
        margins.extend(vertex_margin.min(axis=1))
        supported_bottom.extend(np.min(np.where(vertex_margin >= 0, local[..., 2], np.inf), axis=1))
    for i in range(1, steps, 80):
        end = min(steps, i + 80)
        residual = xyz[i:end] - .5 * (xyz[i-1:end-1] + xyz[i+1:end+1])
        jitter.extend(np.mean(np.sum(residual ** 2, axis=-1), axis=1))
    jitter = np.asarray(jitter)
    by_frame, stretch = {}, []
    for i in sorted(set(range(0, steps + 1, 100)) | set(KEYS) | set(flat_steps) | {steps}):
        if i > steps:
            continue
        by_frame[i] = footprint(xyz[i], faces, table_height)
        length = np.linalg.norm(xyz[i, edges[:, 0]] - xyz[i, edges[:, 1]], axis=1)
        stretch.append(float(np.quantile(length / lengths - 1, .95)))
    diagnostics = {'asset': meta, 'hf_jitter_rms_mm': float(1000 * np.sqrt(jitter.mean())),
                   'hf_jitter_flat_rms_mm': float(1000 * np.sqrt(jitter[3549:].mean())),
                   'min_tabletop_clearance_mm': float((xyz[:, :, 2].min() - table_height) * 1000),
                   'min_lateral_panel_margin_mm': float(1000 * min(margins)),
                   'steps_outside_panel_xy': int(np.sum(np.asarray(margins) < 0)),
                   'peak_height_above_table_m': float(xyz[:, :, 2].max() - table_height),
                   'centerline_rest_m': float(np.linalg.norm(np.diff(rest[line], axis=0), axis=1).sum()),
                   'centerline_reset_m': float(arc[0]),
                   'peak_centerline_extension_from_reset_mm': float((arc.max() - arc[0]) * 1000),
                   'sampled_peak_p95_edge_extension_fraction': max(stretch), 'footprints': by_frame}
    bottom = xyz[:, :, 2].min(axis=1)
    diagnostics['steps_below_tabletop'] = int(np.count_nonzero(bottom < table_height))
    diagnostics['min_world_z_m'] = float(bottom.min())
    diagnostics['min_clearance_over_supported_panel_mm'] = float(1000 * min(supported_bottom))
    diagnostics['steps_below_supported_panel'] = int(np.count_nonzero(np.asarray(supported_bottom) < 0))
    diagnostics['steps_entirely_outside_panel_xy'] = int(np.count_nonzero(np.isinf(supported_bottom)))
    diagnostics['nearest_vertex_to_real_pad_centers_mm'] = {
        row['step']: (np.min(np.linalg.norm(xyz[row['step'], :, None] - row['world_pad_centers_m'], axis=2),
                             axis=0) * 1000).tolist()
        for row in real_spread
    }
    diagnostics['fold_height_above_table_mm'] = {
        i: float((xyz[i, :, 2].max() - table_height) * 1000)
        for i in (0, 10, 25, 100, 220, 400, 1500) if i <= steps
    }
    diagnostics['phase_peak_height_m'] = {
        name: float(xyz[round(100*a):round(100*b), :, 2].max() - table_height)
        for name, (a, b) in PHASES.items()
    }
    diagnostics['phase_hf_jitter_rms_mm'] = {
        name: float(1000 * np.sqrt(jitter[max(0, round(100*a)-1):round(100*b)-1].mean()))
        for name, (a, b) in PHASES.items()
    }
    if meta.get('cuda_graph_configured'):
        with (directory / 'steps.jsonl').open() as stream:
            diagnostics['cuda_graph_steps'] = sum(
                row['diagnostics']['cuda_graph_captured'] for line in stream
                if (row := json.loads(line))['event'] == 'state' and row['step_id'])
    if meta['preset'] == 'newton_stiffgipc':
        iterations = []
        jaw_error = None
        with (directory / 'steps.jsonl').open() as stream:
            for line in stream:
                row = json.loads(line)
                if row['event'] == 'state' and row['step_id']:
                    d = row['diagnostics']
                    iterations.extend(d['newton_iterations'])
                    cap = d['newton_cap']
                    if 'max_jaw_tracking_error_m' in d:
                        jaw_error = d['max_jaw_tracking_error_m']
        native_dt = (meta.get('stiffgipc') or {}).get('dt', .01)
        if len(iterations) != round(steps * .01 / native_dt):
            raise ValueError('Native StiffGIPC solve count differs from the configured timestep')
        diagnostics['newton'] = dict(solves=len(iterations), mean=float(np.mean(iterations)),
                                     max=max(iterations), cap=cap, cap_hits=int(np.sum(np.array(iterations) >= cap)),
                                     max_jaw_tracking_error_m=jaw_error)
    return diagnostics
