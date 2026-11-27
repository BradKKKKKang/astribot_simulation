"""Observe solver nodes and measured finger link frames without modifying them."""
import json

import numpy as np
from scipy.spatial.transform import Rotation

from .prepare import DT


def metric_sample_steps(total, phases, interval):
    """Zero-based steps, including both endpoints of every measured phase."""
    if interval < 1:
        raise ValueError("metrics interval must be positive")
    steps = set(range(0, total, interval)) | {total - 1}
    phases = np.asarray(phases)[:total]
    changes = np.flatnonzero(phases[1:] != phases[:-1])
    steps.update(changes)
    steps.update(changes + 1)
    return steps


class Recorder:
    def __init__(self, path, mesh, meta, trajectory, video):
        self.file = (path / "metrics.jsonl").open("w")
        self.edges = mesh["edges"]
        # Each triangle contributes a third of its rest area to each vertex.
        # Computing these weights once gives the same area fraction at every pose.
        self.vertex_areas = np.bincount(mesh["faces"].ravel(), weights=np.repeat(mesh["areas"], 3),
                                        minlength=len(mesh["points"]))
        self.total_area = self.vertex_areas.sum()
        self.rest_lengths = np.linalg.norm(np.diff(mesh["points"][self.edges], axis=1)[:, 0], axis=1)
        self.table = np.asarray(meta["table_bounds"])
        self.thickness = meta["thickness_m"]
        self.towel = meta.get("asset_name") == "navy_towel"
        self.traj, self.rows = trajectory, []
        self.previous = None
        self.writer = None
        if video:
            import cv2
            self.writer = cv2.VideoWriter(str(path / "demo.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                          20., (800, 600))
            if not self.writer.isOpened():
                raise RuntimeError("Failed to open video encoder")

    def sample(self, i, points, fingers):
        t = self.traj
        row = {"step": i + 1, "time_s": (i+1)*DT, "phase": str(t["phase"][i]) if t else "settle"}
        if fingers is not None:
            if not np.isfinite(fingers).all():
                raise ValueError("Nonfinite measured finger pose")
            rot = Rotation.from_quat(fingers[:, 3:])
            pads = fingers[:, :3] + rot.apply(t["pad_local"])
            center = pads.mean(0)
            row.update(pad_center_m=center.tolist(), pad_gap_m=float(np.linalg.norm(pads[0]-pads[1])),
                       tracking_error_m=float(np.linalg.norm(center-t["tcp"][i])))
        if points is not None:
            if not np.isfinite(points).all():
                raise ValueError("Nonfinite solver nodes")
            lengths = np.linalg.norm(points[self.edges[:, 1]] - points[self.edges[:, 0]], axis=1)
            strain = lengths / self.rest_lengths - 1
            low, high = self.table
            over = np.all((points[:, :2] >= low[:2]) & (points[:, :2] <= high[:2]), axis=1)
            # Distance to the nearest face of the calibrated solid tabletop.
            penetration = np.maximum(np.minimum(points - low, high - points).min(axis=1), 0.)
            # Material area weights in rest space, independent of current mesh stretching.
            off = (points[:, 2] > high[2] + .012) | ~over
            row.update(off_table_area_fraction=float(self.vertex_areas[off].sum() / self.total_area),
                       max_penetration_m=float(penetration.max(initial=0)),
                       max_edge_strain=float(strain.max()), min_z_m=float(points[:, 2].min()),
                       mean_z_m=float(points[:, 2].mean()))
            if self.towel:
                row["whole_clearance_m"] = float(points[:, 2].min() - high[2] - self.thickness / 2)
            if self.previous is not None:
                previous_step, previous_points = self.previous
                velocity = (points - previous_points) / ((i - previous_step) * DT)
                row["rms_node_speed_m_s"] = float(np.sqrt(np.mean(np.sum(velocity**2, axis=1))))
            self.previous = i, points.copy()
            if t is not None:
                if self.towel:
                    row["nearest_pad_distance_m"] = min(
                        float(np.linalg.norm(points - pad, axis=1).min()) for pad in pads)
                patch = points[t["patch_ids"]].mean(0)
                rel = rot[0].inv().apply(patch - center)
                row.update(patch_m=patch.tolist(), patch_in_gripper_m=rel.tolist(),
                           free_edge_z_m=float(points[t["free_ids"], 2].mean()),
                           patch_to_gripper_m=float(np.linalg.norm(rel)))
        self.file.write(json.dumps(row, allow_nan=False) + "\n")
        self.rows.append(row)
        if i % 50 == 0:
            self.file.flush()

    def frame(self, rgb):
        self.writer.write(np.ascontiguousarray(rgb[:, :, :3][:, :, ::-1]))

    @staticmethod
    def summarize(r):
        summary = {}
        if "max_edge_strain" in r[-1]:
            summary.update(max_edge_strain=max(x["max_edge_strain"] for x in r),
                           max_penetration_m=max(x["max_penetration_m"] for x in r),
                           end_rms_speed_m_s=r[-1]["rms_node_speed_m_s"])
        if "tracking_error_m" in r[-1]:
            summary["max_tracking_error_m"] = max(x["tracking_error_m"] for x in r)
        if "patch_m" in r[-1]:
            closed = [x for x in r if x["phase"] == "close"][-1]
            trial = [x for x in r if x["phase"] == "trial"][-1]
            summary["trial_patch_rise_m"] = trial["patch_m"][2] - closed["patch_m"][2]
            summary["trial_patch_to_gripper_m"] = trial["patch_to_gripper_m"]
            summary["trial_pickup"] = bool(summary["trial_patch_rise_m"] > .015 and trial["patch_to_gripper_m"] < .025)
            shake = [x for x in r if x["phase"] == "shake"]
            if shake:
                summary["shake_max_slip_m"] = max(float(np.linalg.norm(np.subtract(
                    x["patch_in_gripper_m"], closed["patch_in_gripper_m"]))) for x in shake)
                summary["shake_min_patch_rise_m"] = min(x["patch_m"][2] - closed["patch_m"][2] for x in shake)
                summary["shake_max_patch_to_gripper_m"] = max(x["patch_to_gripper_m"] for x in shake)
                summary["shake_retained"] = bool(
                    summary["trial_pickup"] and summary["shake_min_patch_rise_m"] >= .16
                    and summary["shake_max_patch_to_gripper_m"] <= .035
                    and summary["shake_max_slip_m"] <= .035)
                if "whole_clearance_m" in shake[0]:
                    summary["shake_min_whole_clearance_m"] = min(x["whole_clearance_m"] for x in shake)
                    summary["whole_towel_airborne"] = summary["shake_min_whole_clearance_m"] >= .01
                    liftoff = next((x for x in r if x["phase"] in ("lift", "hold")
                                    and x["whole_clearance_m"] >= .01), None)
                    summary["whole_towel_liftoff_s"] = liftoff["time_s"] if liftoff else None
                    summary["shake_start_s"] = shake[0]["time_s"]
                    summary["mean_gripper_lift_m"] = float(np.mean([x["pad_center_m"][2] for x in shake])
                                                           - closed["pad_center_m"][2])
                summary["shake_min_off_table_area_fraction"] = min(x["off_table_area_fraction"] for x in shake)
                omega = 2*np.pi*1.5
                times = np.array([x["time_s"] for x in shake])
                basis = np.column_stack((np.ones(len(times)), times-times.mean(),
                                         np.sin(omega*times), np.cos(omega*times)))
                def response(values):
                    a, b = np.linalg.lstsq(basis, values, rcond=None)[0][-2:]
                    return np.hypot(a,b), np.arctan2(b,a)
                drive_amp, driven = response([x["pad_center_m"][2] for x in shake])
                patch_amp, _ = response([x["patch_m"][2] for x in shake])
                amp, free = response([x["free_edge_z_m"] for x in shake])
                lower = [x for x in r if x["phase"] == "lower"][-1]
                summary.update(gripper_amplitude_m=float(drive_amp), patch_amplitude_m=float(patch_amp),
                               free_edge_amplitude_m=float(amp),
                               free_edge_phase_lag_rad=float(np.angle(np.exp(1j*(driven-free)))),
                               released_patch_distance_m=r[-1]["patch_to_gripper_m"],
                               released_after_lower=bool(lower["patch_to_gripper_m"] <= .035
                                   and r[-1]["pad_gap_m"] >= .08 and r[-1]["patch_to_gripper_m"] >= .05))
                if "nearest_pad_distance_m" in r[-1]:
                    summary["final_pad_to_towel_m"] = r[-1]["nearest_pad_distance_m"]
                    summary["released_after_lower"] &= summary["final_pad_to_towel_m"] >= .05
        return summary

    def close(self):
        self.file.close()
        if self.writer:
            self.writer.release()
