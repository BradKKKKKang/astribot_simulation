"""Score measured trajectories and compare them in the Stage 1 head-camera frame."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from . import FOLDERS, OUTPUT, ROOT
from src.simulation_config.asset_catalog import USD_ROOT


def rms_mm(delta):
    return float(1000 * np.sqrt(np.mean(np.sum(delta ** 2, axis=-1))))


def intersection_counts(xyz, faces):
    mesh = o3d.geometry.TriangleMesh()
    mesh.triangles = o3d.utility.Vector3iVector(faces)
    counts = []
    for points in xyz:
        mesh.vertices = o3d.utility.Vector3dVector(points)
        counts.append(len(mesh.get_self_intersecting_triangles()))
    return counts


def projection(points, faces, camera, intrinsics):
    rotation = np.asarray(camera['R'])
    translation = np.asarray(camera['t_m'])
    optical = points @ rotation.T + translation
    xy, _ = cv2.projectPoints(optical, np.zeros(3), np.zeros(3), np.asarray(intrinsics['K']),
                              np.asarray(intrinsics['k1_k2_p1_p2_k3']))
    canvas = np.zeros((720, 1280, 3), np.uint8)
    polygons = np.rint(xy.reshape(-1, 2)[faces]).astype('int32')
    triangles = points[faces]
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    brightness = .58 + .42 * np.abs(normal[:, 2]) / np.maximum(np.linalg.norm(normal, axis=1), 1e-15)
    shades = (brightness[:, None] * [213, 152, 71]).astype('uint8').tolist()
    for i in np.argsort(optical[faces, 2].mean(axis=1))[::-1]:
        cv2.fillConvexPoly(canvas, polygons[i], shades[i])
    return canvas, canvas[:, :, 0] > 0


def iou(a, b):
    return float(np.count_nonzero(a & b) / np.count_nonzero(a | b))


def measure(data, camera, intrinsics, real, hand):
    xyz, faces = data['xyz'].astype('float64'), data['faces']
    start, final = xyz[0], xyz[-1]
    _, before = projection(start, faces, camera, intrinsics)
    rendered, after = projection(final, faces, camera, intrinsics)
    counts = intersection_counts(xyz, faces)
    # Residual relative to the linear interpolation of adjacent 10 ms samples.
    jitter = xyz[1:-1] - (xyz[:-2] + xyz[2:]) / 2
    metric = dict(hold100_rms_mm=rms_mm(final - start), hold20_rms_mm=rms_mm(xyz[20] - start),
                  hf_jitter_rms_mm=rms_mm(jitter), late_hf_jitter_rms_mm=rms_mm(jitter[-20:]),
                  last_20_steps_rms_mm=rms_mm(final - xyz[-21]),
                  centroid_xy_drift_mm=float(np.linalg.norm((final-start).mean(axis=0)[:2])*1000),
                  min_clearance_mm=float((xyz[:, :, 2].min() - .750) * 1000),
                  final_intersection_pairs=counts[-1], max_intersection_pairs=max(counts),
                  intersection_pairs_by_frame=counts, reset_to_hold_silhouette_iou=iou(before, after),
                  real_visible_iou_reset=iou(before & ~hand, real & ~hand),
                  real_visible_iou_hold=iou(after & ~hand, real & ~hand),
                  mean_ms_per_step=float(data['elapsed'].mean() * 1000),
                  max_joint_motion_rad=float(data['joint_motion'].max()),
                  max_reset_error_mm=float(data['reset_error'] * 1000),
                  max_reset_speed_m_s=float(data['reset_speed']))
    contours, _ = cv2.findContours(before.astype('uint8'), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(rendered, contours, -1, (65, 190, 255), 3)
    ys, xs = np.nonzero(before | after)
    return metric, rendered, (xs.min(), ys.min(), xs.max(), ys.max())


def report(samples, output):
    evidence = ROOT / 'outputs/flatten_towel_align'
    calibration = json.loads((evidence / 'dimension_report.json').read_text())
    canvas = np.full((990, 1580, 3), 26, np.uint8)
    def label(text, x, y, size=.53):
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, (230, 230, 230), 1, cv2.LINE_AA)
    label('Blue microfiber towel   /   one-second static hold', 22, 35, .9)
    label('Calibrated head-camera projection. Blue = final mesh, gold = reset outline. Labels give RMS nodal displacement after 1 s.', 22, 65, .56)
    results = {}
    for preset in FOLDERS:
        directory = samples / preset
        results[preset] = dict(config=json.loads((directory / 'config.json').read_text()), episodes=[])
        grasp = directory / 'grasp.json'
        if grasp.is_file():
            results[preset]['dual_arm_smoke'] = json.loads(grasp.read_text())
    with np.load(evidence / 'frame0_evidence.npz') as archive:
        for i, episode in enumerate(calibration['episodes']):
            images, bounds = [], []
            camera = episode['frame0_table']['world_to_camera_cv']
            def mask(key):
                return np.unpackbits(archive[f'ep{i:02}_{key}'], axis=1).astype(bool)
            for preset in FOLDERS:
                with np.load(samples / preset / f'{i:02}.npz') as data:
                    metric, image, box = measure(data, camera, calibration['method']['intrinsics'],
                                                 mask('real_mask'), mask('foreground_hand_mask'))
                results[preset]['episodes'].append({'episode': i,
                    'initial_state_sha256': episode['reset_after']['sidecar_sha256'], **metric})
                images.append(image)
                bounds.append(box)
            x1, y1 = np.min(np.array(bounds)[:, :2], axis=0)
            x2, y2 = np.max(np.array(bounds)[:, 2:], axis=0)
            for j, (image, preset) in enumerate(zip(images, FOLDERS)):
                crop = image[max(0,y1-10):y2+11, max(0,x1-10):x2+11]
                scale = min(303 / crop.shape[1], 105 / crop.shape[0])
                crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                left = 9 + (i % 5) * 315
                top = 81 + (i // 5) * 450 + j * 146
                metric = results[preset]['episodes'][-1]
                label(f"{i:02}  {preset}   {metric['hold100_rms_mm']:.1f} mm", left, top + 17, .49)
                canvas[top+25:top+25+crop.shape[0], left:left+crop.shape[1]] = crop
    for row in results.values():
        metrics = row['episodes']
        row['summary'] = {key: float(np.median([m[key] for m in metrics])) for key in (
            'hold100_rms_mm', 'hold20_rms_mm', 'hf_jitter_rms_mm', 'late_hf_jitter_rms_mm',
            'last_20_steps_rms_mm', 'centroid_xy_drift_mm', 'reset_to_hold_silhouette_iou',
            'real_visible_iou_reset', 'real_visible_iou_hold', 'mean_ms_per_step')}
        row['summary'].update(min_clearance_mm=min(m['min_clearance_mm'] for m in metrics),
                              max_intersection_pairs=max(m['max_intersection_pairs'] for m in metrics),
                              final_intersection_pairs=sum(m['final_intersection_pairs'] for m in metrics))
    output.mkdir(exist_ok=True, parents=True)
    result = dict(layouts=10, steps=100, dt_s=.01, device='cuda:0', ros_domain=int(os.environ['ROS_DOMAIN_ID']),
                  catalog_manifest_sha256=hashlib.sha256((USD_ROOT/'manifest.json').read_bytes()).hexdigest(),
                  method={'rms': 'Euclidean vertex displacement from exact post-reset state in mm.',
                          'hf_jitter': 'RMS of each vertex minus its two-neighbor temporal interpolation at 100 Hz.',
                          'intersections': 'Open3D nonincident self-intersecting triangle pairs at all 101 control frames.',
                          'clearance': 'Minimum vertex z over all control frames minus the 0.750 m support plane.',
                          'timing': 'Camera-free managed_step plus CUDA synchronization. Excludes measurement readbacks.',
                          'iou': 'Rasterized mesh with Stage 1 per-episode extrinsics, intrinsics and lens distortion.',
                          'dual_arm_smoke': 'Separate two-crest fixture on the same dry towel. After closure both S1 pads '
                                            'lift and spread for 80 steps then hold for 20. Motion is measured between '
                                            'steps 20 and 120. The centerline arc sums the lengths of material edges '
                                            'between crests. The chord joins its endpoints. Backstep is the largest '
                                            'single-step decrease in patch span during spreading. Metres, left then right.',
                          'summary': 'Episode medians except global minimum clearance, peak and final pair counts.'},
                  engines=results)
    (output / 'stage2_hold_benchmark.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    if not cv2.imwrite(str(output / 'stage2_hold_comparison.jpg'), canvas):
        raise IOError('Could not write comparison sheet')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('samples', type=Path)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    report(args.samples, args.output)
