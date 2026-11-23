"""CPU checks for the comparison's input identity and geometry contracts."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.diagnostics.cloth_compare_prepare import load_trace, weld_mesh, sha256
from scripts.diagnostics.cloth_compare_report import BACKENDS, validated_cases
from scripts.diagnostics.cloth_compare_run import interpolate_pose


class ClothCompareTests(unittest.TestCase):
    def test_welds_seams_without_changing_surface_area(self):
        p = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]
        points, faces, info = weld_mesh(p, [[0, 1, 2], [3, 4, 5]])
        self.assertEqual(len(points), 4)
        self.assertEqual(info['area_m2'], 1.)
        self.assertEqual(info['boundary_edges'], 4)

    def test_disconnected_components_must_be_explicit(self):
        p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [3, 0, 0], [4, 0, 0], [3, 1, 0]])
        with self.assertRaisesRegex(ValueError, 'connected'):
            weld_mesh(p, [[0, 1, 2], [3, 4, 5]])
        _, _, info = weld_mesh(p, [[0, 1, 2], [3, 4, 5]], require_connected=False)
        self.assertEqual(info['component_vertices'], [3, 3])

    def test_degenerate_triangles_rejected(self):
        with self.assertRaisesRegex(ValueError, 'degenerate'):
            weld_mesh([[0, 0, 0], [1, 0, 0], [1, 0, 0]], [[0, 1, 2]])

    def test_complete_trace_and_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            commands = [{'arm': {'position': [i*.001]}} for i in range(2430)]
            (p/'commands.json').write_text(json.dumps(commands))
            rows = [{'event': 'metadata', 'dt': .01}, {'event': 'state', 'step_id': 0}]
            for i, command in enumerate(commands, 1):
                rows.extend([{'event': 'command', 'step_id': i, 'commands': command},
                             {'event': 'state', 'step_id': i}])
            (p/'steps.jsonl').write_text('\n'.join(map(json.dumps, rows)))
            self.assertEqual(len(load_trace(p)[1]), 2431)
            commands[500]['arm']['position'] = [99.]
            (p/'commands.json').write_text(json.dumps(commands))
            with self.assertRaisesRegex(ValueError, 'does not match'):
                load_trace(p)

    def test_quaternion_sign_does_not_change_interpolated_motion(self):
        a = np.array([[0., 0., 0., 0., 0., 0., 1.]])
        b = np.array([[1., 0., 0., 0., 0., 0., -1.]])
        result = interpolate_pose(a, b, .5)
        np.testing.assert_allclose(result, [[.5, 0., 0., 0., 0., 0., 1.]])

    def test_report_rejects_incomplete_or_mismatched_matrix(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            inputs = {}
            for name in ('motion.npz', 'colliders.npz', 'table.npz', 'tshirt.npz', 'simready.npz'):
                (root/name).write_text(name)
                inputs[name] = sha256(root/name)
            (root/'manifest.json').write_text(json.dumps({'steps': 2430, 'parameters': {},
                'assets': {'tshirt': {'mass_kg': .18}, 'simready': {'mass_kg': .272067}},
                'prepared_sha256': inputs}))
            digest = sha256(root/'manifest.json')
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                validated_cases(root)
            for asset in ('tshirt', 'simready'):
                for backend in BACKENDS:
                    case = root/f'{asset}_{backend}'
                    case.mkdir()
                    status = {'asset': asset, 'backend': backend, 'status': 'completed',
                              'full_motion': True, 'completed_steps': 2430,
                              'iterations': 32, 'substeps': 4, 'dt_s': .01,
                              'input_sha256': inputs,
                              'manifest_sha256': digest}
                    (case/'status.json').write_text(json.dumps(status))
                    (case/'metrics.jsonl').write_text('\n'.join(json.dumps({
                        'step': step, 'robot_boundary_error_m': 0.}) for step in range(0,2431,5)))
            self.assertEqual(len(validated_cases(root)[1]), 6)
            status['substeps'] = 2
            (case/'status.json').write_text(json.dumps(status))
            with self.assertRaisesRegex(ValueError, 'schedules differ'):
                validated_cases(root)
            status['substeps'] = 4
            (case/'status.json').write_text(json.dumps(status))
            with (case/'metrics.jsonl').open('a') as stream:
                stream.write('\n'+json.dumps({'step': 2435, 'robot_boundary_error_m': .35}))
            with self.assertRaisesRegex(ValueError, 'sequence missing'):
                validated_cases(root)
            # An explicitly detected numerical failure may be shown only up
            # to its verified samples; unrelated runtime failures are rejected.
            status.update(status='error', completed_steps=20, failed_step=25,
                          failure_kind='numerical_instability', valid_sample_steps=[0, 5, 10, 15, 20])
            (case/'status.json').write_text(json.dumps(status))
            (case/'metrics.jsonl').write_text('\n'.join(json.dumps({
                'step': step, 'robot_boundary_error_m': 0.}) for step in status['valid_sample_steps']))
            self.assertEqual(len(validated_cases(root)[1]), 6)
            status['failure_kind'] = 'runtime_error'
            (case/'status.json').write_text(json.dumps(status))
            with self.assertRaisesRegex(ValueError, 'unresolved runtime'):
                validated_cases(root)
            status['failure_kind'] = 'numerical_instability'
            status['valid_sample_steps'] = [0, 5, 10]
            (case/'status.json').write_text(json.dumps(status))
            with self.assertRaisesRegex(ValueError, 'failure boundary'):
                validated_cases(root)
            status['valid_sample_steps'] = [0, 5, 10, 15, 20]
            (case/'status.json').write_text(json.dumps(status))
            (case/'metrics.jsonl').write_text('\n'.join(json.dumps({
                'step': step, 'robot_boundary_error_m': .35}) for step in status['valid_sample_steps']))
            with self.assertRaisesRegex(ValueError, 'robot boundary mismatch'):
                validated_cases(root)
            status.update(failure_kind='contact_capacity_exceeded', failure_stage='initialization',
                          failed_step=0, completed_steps=0, valid_sample_steps=[])
            (case/'status.json').write_text(json.dumps(status))
            (case/'metrics.jsonl').unlink()
            self.assertEqual(len(validated_cases(root)[1]), 6)
            (root/'motion.npz').write_text('changed after simulation')
            with self.assertRaisesRegex(ValueError, 'prepared data changed'):
                validated_cases(root)


if __name__ == '__main__':
    unittest.main()
