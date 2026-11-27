"""CPU checks for the temporary S1 surface-cloth experiment."""
import itertools
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.white_cloth_shake.measure import Recorder, metric_sample_steps
from scripts.white_cloth_shake.prepare import DT, surface_topology
from scripts.white_cloth_shake.trajectory import phases


class WhiteClothShakeTest(unittest.TestCase):
    def test_open_oriented_shell(self):
        points = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        areas, edges, incidence = surface_topology(points, faces)
        self.assertAlmostEqual(areas.sum(), 1.)
        self.assertEqual(len(edges), 5)
        self.assertEqual((incidence == 1).sum(), 4)
        invalid_faces = (faces[[0, 0]], [[0, 1, 2], [3, 2, 0]], [[0, 1, 4]], [[0, 0, 1]])
        for invalid in invalid_faces:
            with self.subTest(faces=invalid), self.assertRaises(ValueError):
                surface_topology(points, np.asarray(invalid))

    def test_trajectory_holds_jaws_closed_for_three_cycles(self):
        phase, tcp, grip = phases(np.zeros(3))
        self.assertEqual([k for k, _ in itertools.groupby(phase)],
                         ["settle", "approach", "close", "trial", "lift", "hold",
                          "shake", "lower", "release", "retreat", "rest"])
        z = tcp[phase == "shake", 2] - tcp[phase == "hold"][-1, 2]
        self.assertAlmostEqual(len(z)*DT, 2.)
        self.assertEqual(np.count_nonzero((z[:-1] > 0) & (z[1:] <= 0)), 3)
        self.assertAlmostEqual(np.max(z), .03, places=4)
        self.assertTrue(np.all(grip[phase == "shake"] == 100.))
        self.assertTrue(np.all(grip[phase == "rest"] == 0.))

    def test_probe_can_pass_while_shake_fails(self):
        phases = ["close", "trial", "shake", "shake", "shake", "shake", "lower", "rest"]
        heights = [0., .03, 0., 0., 0., 0., 0., 0.]
        rows = []
        for i, (phase, z) in enumerate(zip(phases, heights)):
            gap = .2 if phase == "shake" else .002
            rows.append(dict(phase=phase, time_s=i*DT, patch_m=[0., 0., z],
                             pad_center_m=[0., 0., z + gap], pad_gap_m=.001,
                             patch_in_gripper_m=[0., 0., gap], patch_to_gripper_m=gap,
                             off_table_area_fraction=.25, free_edge_z_m=.75))
        result = Recorder.summarize(rows)
        self.assertTrue(result["trial_pickup"])
        self.assertFalse(result["shake_retained"])
        self.assertFalse(result["released_after_lower"])


class NavyTowelTest(unittest.TestCase):
    def test_vbd_table_keeps_point_contacts_and_only_pads_get_edge_face_pairs(self):
        import pytest
        newton = pytest.importorskip("newton")
        pytest.importorskip("isaaclab_newton")
        import warp as wp
        from scripts.white_cloth_shake.prepare import FINGERS
        from scripts.white_cloth_shake.simulate import physics_config
        from scripts.white_cloth_shake.towel_vbd import collision_pipeline

        reference = physics_config("vbd", "shake", towel=True)
        pads = physics_config("vbd", "shake", towel=True, vbd_contact="pads")
        self.assertEqual(reference.num_substeps, 4)
        self.assertTrue(reference.use_cuda_graph and pads.use_cuda_graph)
        self.assertTrue(reference.solver_cfg.proxies[0].collision_pipeline.enable_rigid_soft_full_surface_contact)
        self.assertTrue(callable(pads.solver_cfg.proxies[0].collision_pipeline))
        builder = newton.ModelBuilder()
        for name in ("TabletopContact", *FINGERS):
            body = builder.add_body(label=name)
            builder.add_shape_box(body, hx=.1, hy=.1, hz=.01)
        visual = newton.ModelBuilder.ShapeConfig(has_shape_collision=False, has_particle_collision=False)
        builder.add_shape_box(body, hx=.1, hy=.1, hz=.01, cfg=visual)
        builder.add_cloth_grid(pos=(0., 0., .01), rot=wp.quat_identity(), vel=(0., 0., 0.),
                               dim_x=2, dim_y=2, cell_x=.01, cell_y=.01, mass=.001)
        model = builder.finalize(device="cpu")
        pipeline = collision_pipeline(model)
        self.assertIn(0, pipeline.soft_rigid_contact_pairs.numpy()[:, 1])
        self.assertEqual(pipeline.soft_contact_max, 3 * model.particle_count + 2 * (model.edge_count + model.tri_count))
        for pairs in (pipeline.soft_edge_rigid_pairs, pipeline.soft_face_rigid_pairs):
            self.assertEqual(set(pairs.numpy()[:, 1]), {1, 2})

    def test_sparse_metrics_keep_phase_endpoints_and_use_elapsed_time(self):
        phases = ["close"] * 4 + ["trial"] * 4 + ["lift"] * 3
        self.assertEqual(metric_sample_steps(9, phases, 5), {0, 3, 4, 5, 7, 8})
        points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., .02]])
        mesh = dict(points=points, edges=np.array([[0, 1], [1, 2], [2, 0]]),
                    faces=np.array([[0, 1, 2]]), areas=np.array([.5]))
        meta = dict(table_bounds=[[0, 0, -1], [1, 1, 0]], thickness_m=.002)
        with TemporaryDirectory() as out:
            recorder = Recorder(Path(out), mesh, meta, None, False)
            try:
                recorder.sample(0, points, None)
                self.assertAlmostEqual(recorder.rows[-1]["off_table_area_fraction"], 1 / 3)
                recorder.sample(5, points + [0., 0., 5 * DT], None)
                self.assertAlmostEqual(recorder.rows[-1]["rms_node_speed_m_s"], 1.)
            finally:
                recorder.close()

    def test_metric_glb_and_center_fold_fit_table(self):
        from scripts.white_cloth_shake.towel import SOURCE, THICKNESS, centered_table_pose
        from src.simulation_config.glb_geometry import read_glb

        glb = read_glb(SOURCE)
        primitive, = glb["primitives"]
        v = primitive["vertices"]
        flat = np.column_stack((v[:, 0], -v[:, 2], v[:, 1]))
        np.testing.assert_allclose(np.ptp(flat, axis=0), [.5, 1., 0.])
        areas, edges, _ = surface_topology(flat, primitive["faces"])
        self.assertAlmostEqual(areas.sum(), .50)
        color = glb["document"]["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"]
        self.assertTrue(0 < color[0] < color[1] < color[2] < .12)

        world = centered_table_pose(flat, [.6, 0., .756])
        np.testing.assert_allclose((world.min(0) + world.max(0))[:2]/2, [.6, 0.], atol=1e-7)
        self.assertAlmostEqual(world[:, 2].min() - THICKNESS/2 - .75, .005)
        self.assertGreater(world[np.linalg.norm(flat, axis=1).argmin(), 2], .80)
        rest_lengths = np.linalg.norm(flat[edges[:, 1]] - flat[edges[:, 0]], axis=1)
        folded_lengths = np.linalg.norm(world[edges[:, 1]] - world[edges[:, 0]], axis=1)
        self.assertLessEqual(np.max(folded_lengths / rest_lengths), 1.00001)

    def test_vertical_center_lift_and_release(self):
        from scripts.white_cloth_shake.towel_motion import towel_phases
        phase, tcp, grip = towel_phases(np.array([.60, 0., .79]))
        held = np.isin(phase, ("trial", "lift", "hold", "shake", "lower"))
        self.assertTrue(np.all(grip[held] == 100.))
        np.testing.assert_allclose(tcp[held, :2], np.tile([.60, 0.], (held.sum(), 1)))
        self.assertGreater(tcp[phase == "shake", 2].min() - .79, .58)
        self.assertTrue(np.all(grip[phase == "rest"] == 0.))

    def test_supported_corner_fails_even_if_center_tracks(self):
        labels = ["close", "trial", "hold", "shake", "shake", "shake", "shake", "lower", "rest"]
        z = [0., .03, .6, .6, .6, .6, .6, .5, 0.]
        rows = [dict(phase=p, time_s=i*DT, patch_m=[0., 0., h], pad_center_m=[0., 0., h],
                     pad_gap_m=.09, patch_to_gripper_m=.001, patch_in_gripper_m=[0., 0., .001],
                     whole_clearance_m=(0. if i == 4 else .10), off_table_area_fraction=.99,
                     free_edge_z_m=.75) for i, (p, h) in enumerate(zip(labels, z))]
        result = Recorder.summarize(rows)
        self.assertTrue(result["shake_retained"])
        self.assertFalse(result["whole_towel_airborne"])
