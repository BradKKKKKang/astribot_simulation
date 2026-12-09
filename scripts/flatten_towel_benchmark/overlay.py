"""Compose the ep00 comparison from real JPEGs and the three managed head videos."""
import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import yaml

from src.evaluation.demo import FPS, sample_due
from . import FOLDERS, LAYOUTS, ROOT
from .replay_metrics import KEYS, PHASES, health, phase, tracking


def towel_mask(image):
    # Stage 1 native BGR cuts, scaled component area for a 640 x 360 comparison grid.
    b, g, r = cv2.split(image.astype(np.int16))
    mask = ((b - r > 40) & (b - g > 20) & (b > 55)).astype('uint8')
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), 'uint8'))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    keep = stats[:, cv2.CC_STAT_AREA] >= 13
    keep[0] = False
    return keep[labels].astype('uint8')


def contours(image, mask, color):
    outlines, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(image, outlines, -1, color, 2, cv2.LINE_AA)


def panel(image, legend):
    bar = np.full((32, image.shape[1], 3), (32, 27, 23), np.uint8)
    cv2.putText(bar, legend, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, .53, (250, 250, 250), 1, cv2.LINE_AA)
    return np.vstack((bar, image))


@contextmanager
def encoder(path, size):
    width, height = size
    command = ['ffmpeg', '-v', 'error', '-nostdin', '-filter_threads', '1', '-f', 'rawvideo', '-pixel_format', 'bgr24',
               '-video_size', f'{width}x{height}', '-framerate', str(FPS), '-i', '-', '-an', '-c:v',
               'libx264', '-threads', '2', '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p',
               '-movflags', '+faststart', str(path)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        yield process.stdin
    finally:
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError(f'Video encoding failed for {path}')


def flat_measurements(source, stage1):
    samples = []
    with np.load(ROOT / 'outputs/flatten_towel_align/measurement_evidence.npz') as evidence:
        for frame in stage1['episodes'][0]['flat_frames']:
            t = frame['head_timestamp_s'] - source['start_epoch_s']
            if 0 <= t <= source['samples'] / 100:
                xy = evidence[f"ep00_f{frame['frame']}_tabletop_world_m"][:, :2]
                samples.append(dict(step=round(100*t), time_s=t, native_rgb_frame=frame['frame'],
                                    area_m2=cv2.contourArea(np.ascontiguousarray(xy, dtype=np.float32)),
                                    span_m=frame['bbox_dimensions_m'], hem_extents_m=frame['hem_extents_m']))
    return samples


def compose(root, trials, output, baseline=None, previous_material=None, catalog=None):
    source_dir = root / 'towel00'
    source = json.loads((source_dir / 'source.json').read_text())
    n = source['samples']
    if n != 5500:
        raise ValueError('ep00 phase annotations cover steps 0 through 5500')
    steps = [i for i in range(n + 1) if sample_due(i) or i == n]
    offsets = source['camera']['head_rgbd']
    if any(str(step) not in offsets for step in steps):
        raise ValueError('Extract all real head frames with --head-video')
    calibration = json.loads((ROOT / 'outputs/flatten_towel_align/dimension_report.json').read_text())
    real_flat = flat_measurements(source, calibration)
    real_spread = [
        dict(step=round(100 * (sample['head_timestamp_s'] - source['start_epoch_s'])),
             native_rgb_frame=sample['frame'], span_m=sample['span_m'],
             world_pad_centers_m=sample['world_pad_centers_m'])
        for sample in calibration['episodes'][0]['air_samples']
        if 0 <= sample['head_timestamp_s'] - source['start_epoch_s'] <= n / 100
    ]
    directories = {}
    if catalog is not None:
        catalog = catalog.resolve(strict=True)
        asset_record = json.loads(catalog.read_text())['assets']['blue_microfiber_towel']
    with np.load(source_dir / 'real.npz') as real:
        engines = {}
        for engine, trial in trials.items():
            directory, = trial.glob('physics/*/episode-*/head.mp4')
            directory = directories[engine] = directory.parent
            stats = tracking(trial, real, directory)
            timing = health(directory, n, [f['step'] for f in real_flat], calibration['method']['table'], real_spread)
            if timing['asset']['preset'] != engine:
                raise ValueError(f'Expected {engine} in {directory}')
            if catalog is not None:
                layout = LAYOUTS / FOLDERS[engine] / '00.yaml'
                fixed = yaml.safe_load(layout.read_text())
                placement = fixed['scene']['overrides']['objects']['towel']['placement']
                sidecar = placement['initial_nodal_state']
                digest = hashlib.sha256((layout.parent / sidecar['path']).read_bytes()).hexdigest()
                if (fixed['runtime']['simulation'] != stats['runtime'] or digest != sidecar['sha256']
                        or digest != stats['initial_nodal_sha256']
                        or ('clearance' in placement and stats['initial_clearance_m'] != placement['clearance'])):
                    raise ValueError(f'{engine}: replay and fixed layout differ')
                for key, record in [('usd_sha256', asset_record['physics']['dry']['newton']),
                                    ('geometry_sha256', asset_record['geometry'])]:
                    sha = hashlib.sha256((catalog.parent / record['path']).read_bytes()).hexdigest()
                    if sha != record['sha256'] or sha != timing['asset'][key]:
                        raise ValueError(f'{engine}: replay and published {key} differ')
                if engine == 'newton_stiffgipc' and timing['asset'].get('stiffgipc') != asset_record['stiffgipc']['dry']:
                    raise ValueError('Replay and published StiffGIPC profiles differ')
                # Some solver controls live in the catalog rather than in the USD layer.
                keys = {'areal_density_kg_m2', 'thickness_m'}
                if engine in ('newton', 'newton_vbd'):
                    keys.update({'vbd_pad_contact', 'vbd_friction', 'vbd_support_contact_ke',
                                 'iterations', 'self_collision', 'contact_offset_m'})
                declared = asset_record['physics']['dry']['newton']['material']
                if any(timing['asset']['material'].get(k) != declared.get(k) for k in keys):
                    raise ValueError(f'{engine}: replay and published solver controls differ')
            engines[engine] = dict(trial=str(trial.relative_to(root)), **stats, **timing, timeline=[])
            measured = [timing['footprints'][row['step']] for row in real_flat]
            engines[engine]['flat_window'] = {
                'mean_area_m2': float(np.mean([row['area_m2'] for row in measured])),
                'mean_span_m': np.mean([row['span_m'] for row in measured], axis=0).tolist(),
                'mean_area_fraction_of_real': float(np.mean([sim['area_m2'] / ref['area_m2']
                                                             for sim, ref in zip(measured, real_flat)])),
            }
    cv2.setNumThreads(1)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp, ExitStack() as stack:
        temp = Path(tmp)
        captures, writers = {}, {}
        for engine, directory in directories.items():
            cap = captures[engine] = cv2.VideoCapture(str(directory / 'head.mp4'))
            stack.callback(cap.release)
            if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != len(steps) or cap.get(cv2.CAP_PROP_FPS) != FPS:
                raise ValueError(f'Frame count or cadence mismatch in {directory}')
            writers[engine] = stack.enter_context(encoder(temp / f'ep00_overlay_{engine}.mp4', (1920, 392)))
        grid = (stack.enter_context(encoder(temp / 'ep00_three_engines_overlay.mp4', (1280, 784)))
                if len(trials) == 3 else None)
        sheet = []
        for step in steps:
            frame = cv2.imread(str(source_dir / f'real_head_rgbd_{step:04}.jpg'))
            ref = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
            real_mask = towel_mask(ref)
            stamp = f'{step/100:05.2f} s  |  step {step}'
            first = panel(ref, f'Real head camera  |  {stamp}  |  {phase(step).replace("_", " ")}')
            overlays, row = [], [first]
            for engine, cap in captures.items():
                ok, frame = cap.read()
                if not ok:
                    raise IOError(f'{engine} head.mp4 truncated at step {step}')
                sim = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
                mask = towel_mask(sim)
                union = np.sum(real_mask | mask)
                if not union:
                    raise ValueError(f'Both masks empty at {step}')
                iou = float(np.sum(real_mask & mask) / union)
                engines[engine]['timeline'].append(dict(step=step, phase=phase(step), iou=iou,
                    real_mask_px=int(real_mask.sum()), sim_mask_px=int(mask.sum()), real_offset_s=offsets[str(step)]))
                blend = cv2.addWeighted(ref, .55, sim, .45, 0.)
                contours(blend, real_mask, (255, 255, 255))
                contours(blend, mask, (50, 255, 50))
                overlay = panel(blend, f'{engine}   |   IoU {iou:.3f}   |   real white / sim green')
                raw = panel(sim, engine + '  |  simulated head camera')
                writers[engine].write(np.hstack((first, raw, overlay)).tobytes())
                overlays.append(overlay)
                row.extend((raw, overlay))
            if grid is not None:
                grid.write(np.vstack((np.hstack((first, overlays[0])), np.hstack(overlays[1:]))).tobytes())
            if step in KEYS:
                sheet.append(np.hstack(row))
        label = 'three_engines' if grid is not None else next(iter(trials))
        if not cv2.imwrite(str(temp / f'ep00_{label}_keyframes.jpg'), np.vstack(sheet),
                           [cv2.IMWRITE_JPEG_QUALITY, 94]):
            raise IOError('Could not save keyframe sheet')
        stack.close()
        for data in engines.values():
            data['silhouette_iou'] = {}
            for name in ['overall', *PHASES]:
                values = [r['iou'] for r in data['timeline'] if name == 'overall' or r['phase'] == name]
                data['silhouette_iou'][name] = dict(mean=float(np.mean(values)), median=float(np.median(values)), n=len(values))
        report = dict(source_file=source['file'], start_epoch_s=source['start_epoch_s'], steps=n, fps=FPS,
                      control_path='Atlas / Astribot SDK simulation_capture -> ROS2 managed step -> Isaac Lab -> ROS2 snapshot / SDK bind_feedback',
                      real_recording_label=source['label'],
                      mean_abs_real_head_time_error_ms=float(np.mean([abs(offsets[str(s)]) for s in steps]) * 1000),
                      max_real_head_time_error_ms=1000*max(abs(offsets[str(s)]) for s in steps),
                      frames=len(steps), real_flat_measurements=real_flat, real_spread_measurements=real_spread,
                      phase_bounds_seconds=PHASES,
                      verified_catalog=str(catalog) if catalog is not None else None,
                      metrics={'tracking': 'Returned managed ROS joint position minus interpolated measured state. 20 angular joints and two gripper percentages, fixed chassis excluded.',
                               'mask': '640x360 unregistered head RGB, B-R>40, B-G>20, B>55, 3x3 close and components >=13 pixels. Visible silhouette and pixel footprint include camera and occlusion error.',
                               'geometry': '1 mm raster union of XY triangles and minimum-area bounding rectangle in metres. Real tabletop spans use Stage 1 calibrated flat-frame mask measurements. Table plane world z=0.750 m.',
                               'spread': 'Nearest simulated vertex to each real encoder-derived pad center at matched two-hand spread frames, left then right. Includes robot and cloth tracking error.',
                               'jitter': 'RMS nodal displacement from the midpoint of adjacent 100 Hz positions. Includes commanded acceleration. Flat interval starts at 35.5 s.',
                               'timing': 'Managed reset through final step, including ROS round trips, rendering and diagnostic recording.'},
                      engines=engines)
        if baseline:
            report['baseline'] = {}
            fields = ('trial', 'steps', 'status', 'asset', 'runtime', 'silhouette_iou', 'flat_window',
                      'hf_jitter_rms_mm', 'min_tabletop_clearance_mm', 'steps_below_tabletop', 'newton',
                      'angular_rmse_rad', 'gripper_rmse_pp', 'wall_s', 'wall_ms_per_step')
            for path in baseline:
                previous = json.loads(path.read_text())
                for key, row in previous['engines'].items():
                    if key in report['baseline']:
                        raise ValueError(f'Duplicate baseline for {key} in {path}')
                    report['baseline'][key] = {name: value for name, value in row.items() if name in fields}
        if previous_material is not None:
            before = json.loads(previous_material.read_text())['deformable']
            changes = {}
            for engine, data in engines.items():
                asset = data['asset']
                native = engine == 'newton_stiffgipc'
                original = dict(before['stiffgipc' if native else 'variants']['dry'])
                if native:
                    original.setdefault('jaw_weld_strength', 1e4)
                current = asset['stiffgipc' if native else 'material']
                if not native and catalog is not None:
                    current = asset_record['physics']['dry']['newton']['material']
                changes['native_profile' if native else 'dry_material'] = {
                    k: {'before': original.get(k), 'after': v} for k, v in current.items() if original.get(k) != v
                }
            report['parameter_changes'] = changes
            if baseline:
                changes['physics_substeps'] = {
                    key: dict(before=report['baseline'][key]['runtime']['physics_substeps'],
                              after=row['runtime']['physics_substeps'])
                    for key, row in engines.items() if key in report['baseline']
                    and row['runtime']['physics_substeps'] != report['baseline'][key]['runtime']['physics_substeps']
                }
        filename = 'ep00_replay_report.json' if grid is not None else f'ep00_{label}_report.json'
        (temp / filename).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        for path in temp.iterdir():
            path.replace(output / path.name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT / 'outputs/flatten_towel_replay')
    parser.add_argument('--output', type=Path, help='Output directory (default: --root)')
    parser.add_argument('--baseline', type=Path, nargs='+', help='Include earlier overall or individual engine reports')
    parser.add_argument('--previous-material', type=Path, help='Compare captured settings with an archived towel asset JSON')
    parser.add_argument('--catalog', type=Path, help='Verify captured layers and native profile against this USD manifest')
    parser.add_argument('--only', choices=FOLDERS, help='Review a completed engine while other trials run')
    for name in FOLDERS:
        parser.add_argument('--' + name.replace('_', '-'), type=Path, default=Path(name),
                            help='Trial directory relative to --root')
    args = parser.parse_args()
    selected = [args.only] if args.only else FOLDERS
    compose(args.root, {e: args.root / getattr(args, e) for e in selected}, args.output or args.root,
            args.baseline, args.previous_material, args.catalog)
