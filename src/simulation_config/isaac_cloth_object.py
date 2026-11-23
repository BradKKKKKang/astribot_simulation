"""Temporary nodal grasp used by the folding experiment during reset."""
import numpy as np


def center_grasp_particles(points, radius_m):
    """Select a small material patch around the garment's geometric center.

    Use rest-space geometry so selection is independent of pose and episode.
    Snap the bounding-box center onto the sewn surface (the center may be inside
    the shirt), then include nearby particles, including the opposite layer.
    """
    center = (points.min(0) + points.max(0)) / 2
    nearest = int(np.argmin(np.linalg.norm(points - center, axis=1)))
    selected = np.flatnonzero(np.linalg.norm(points - points[nearest], axis=1) <= radius_m)
    if len(selected) == len(points):
        raise ValueError('cloth grasp radius must leave free particles to drape')
    return selected



def grasp_patch(body, radius):
    rest = body.data.default_nodal_state_w.torch[0, :, :3].cpu().numpy()
    pins = center_grasp_particles(rest, radius)
    return pins, body.data.nodal_pos_w.torch[:, pins].clone()


def hold_patch(body, patch):
    # PhysX surface bodies expose no kinematic targets. Write just the held
    # nodes into the current state at the reset substep boundary on both engines.
    pins, positions = patch
    state = body.data.nodal_state_w.torch.clone()
    state[:, pins, :3] = positions
    state[:, pins, 3:] = 0
    body.write_nodal_state_to_sim_index(state)
