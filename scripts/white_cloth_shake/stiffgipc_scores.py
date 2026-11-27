"""Physical and task metrics for the single-towel robustness study."""

import numpy as np
from scipy.signal import periodogram
from scipy.spatial import cKDTree, ConvexHull

from .measure import Recorder


class MeshScores:
    def __init__(self, rest, faces):
        self.faces = faces
        p = rest.astype(float)[faces]
        e, f = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        self.a = np.linalg.norm(e, axis=1)
        self.b = (e * f).sum(axis=1) / self.a
        self.h = np.linalg.norm(np.cross(e, f), axis=1) / self.a
        self.area = self.a * self.h / 2
        edges = np.sort(
            np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1
        )
        owners = np.tile(np.arange(len(faces)), 3)
        order = np.lexsort(edges.T)
        twins = np.flatnonzero(np.all(edges[order[:-1]] == edges[order[1:]], axis=1))
        self.left, self.right = owners[order[twins]], owners[order[twins + 1]]

    def principal_stretches(self, e, f):
        u = e / self.a[:, None]
        v = (f - u * self.b[:, None]) / self.h[:, None]
        x, y, z = (u * u).sum(axis=1), (v * v).sum(axis=1), (u * v).sum(axis=1)
        return np.sqrt((x + y + np.sqrt((x - y) ** 2 + 4 * z * z)) / 2)

    def peak_stretch(self, points):
        p = points[self.faces].astype(float)
        return float(self.principal_stretches(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]).max())

    def sample(self, points):
        p = points[self.faces].astype(float)
        e, f = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        normal = np.cross(e, f)
        normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 1e-16)
        sharp = 100 * np.mean(
            np.sum(normal[self.left] * normal[self.right], axis=1) < np.cos(np.pi / 4)
        )
        stretch = self.principal_stretches(e, f)
        order = np.argsort(stretch)
        q = order[np.searchsorted(np.cumsum(self.area[order]), 0.99 * self.area.sum())]
        return [float(sharp), float(100 * (stretch[q] - 1)), float(stretch.max())]


def summarize(rows, its, shape, margins, spec, cap, initial, final, mesh, drag_support):
    full = rows[-1]["phase"] == "rest"
    rec = Recorder.summarize(rows if full else rows[:121])
    result = dict(
        task_pass=False,
        cap_hits=int(np.sum(np.asarray(its) >= cap)),
        newton_p99=float(np.percentile(its, 99)),
        newton_peak=int(max(its)),
        newton_total=int(sum(its)),
        table_margin_min_m=min(margins),
        table_edge_crossed=bool(min(margins) < 0),
        full=full,
        trial_pickup=rec["trial_pickup"],
    )
    if shape:
        values = np.asarray(shape)
        result.update(
            sharp_pct=float(np.median(values[:, 0])),
            strain_p99_pct=float(np.median(values[:, 1])),
            max_stretch=float(values[:, 2].max()),
        )
    if not result["full"]:
        return result
    motion = spec["motion"]
    if motion in ("shake", "shake3"):
        shake = [r for r in rows if r["phase"] == "shake"]
        free = np.array([r["free_edge_z_m"] for r in shake])
        drive = np.array([r["pad_center_m"][2] for r in shake])
        frequency = 3.0 if motion == "shake3" else 1.5
        t = np.arange(len(free)) * 0.01
        fit = np.column_stack(
            (
                0 * t + 1,
                t - t.mean(),
                np.sin(2 * np.pi * frequency * t),
                np.cos(2 * np.pi * frequency * t),
            )
        )
        coeff = np.linalg.lstsq(fit, np.column_stack((free, drive)), rcond=None)[0][-2:]
        phases = np.arctan2(coeff[1], coeff[0])
        freq, power = periodogram(free, fs=100.0, window="hann", detrend="linear")
        high = freq >= 10
        result.update(
            corner_hf_mm=float(1000 * np.sqrt(power[high].sum() * (freq[1] - freq[0]))),
            phase_deg=float(np.rad2deg(np.angle(np.exp(1j * (phases[1] - phases[0]))))),
            amplitude_mm=float(1000 * np.linalg.norm(coeff[:, 0])),
            retained=rec["shake_retained"],
            airborne=rec["whole_towel_airborne"],
            released=rec["released_after_lower"],
            slip_mm=1000 * rec["shake_max_slip_m"],
        )
        result["task_pass"] = all(
            result[k] for k in ("trial_pickup", "retained", "airborne", "released")
        )
    else:
        action = [r for r in rows if r["phase"] == motion]
        held = max(r["patch_to_gripper_m"] for r in action) < 0.035
        released = rows[-1]["pad_gap_m"] >= 0.08 and rows[-1]["nearest_pad_distance_m"] >= 0.05
        result.update(retained=held, released=bool(released))
        if motion == "drag":
            travel = action[-1]["patch_m"][1] - action[0]["patch_m"][1]
            com = float(np.mean(final[:, 1] - initial[:, 1]))
            assert len(drag_support) == len(action)
            supported = np.mean(drag_support)
            result.update(
                patch_travel_m=travel, cloth_travel_m=com, table_supported_fraction=float(supported)
            )
            achieved = travel >= 0.09 and com >= 0.04 and supported >= 0.8
        else:
            flat = mesh["points"][:, :2]
            left = np.flatnonzero(flat[:, 0] < -0.04)
            mirror = flat[left].copy()
            mirror[:, 0] *= -1
            _, right = cKDTree(flat).query(mirror)
            gap = float(np.median(np.linalg.norm(final[left, :2] - final[right, :2], axis=1)))
            area = ConvexHull(final[:, :2]).volume / ConvexHull(initial[:, :2]).volume
            result.update(mirrored_gap_m=gap, footprint_hull_ratio=float(area))
            achieved = gap <= 0.09 and 0.35 <= area <= 0.75
        result["task_pass"] = bool(result["trial_pickup"] and held and released and achieved)
    result["end_height_mm"] = (rows[-1]["mean_z_m"] - 0.75) * 1000
    return result
