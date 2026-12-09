"""Single-world, one-way S1 cloth solver configuration."""
from dataclasses import MISSING
from isaaclab.utils import configclass
from isaaclab_newton.physics.newton_manager_cfg import NewtonSolverCfg
from src.simulation_config.towel_contacts import S1_PADS


@configclass
class StiffGIPCSolverCfg(NewtonSolverCfg):
    class_type: str = "src.stiffgipc.solver:StiffGIPCManager"
    material: dict = MISSING
    profile: dict = MISSING
    support_suffix: str = MISSING
    pad_names: tuple[str, ...] = S1_PADS
    support_orientation_wxyz: tuple[float, ...] | None = None


def scene_solver(cloth, specs):
    """Select the collision panel for the cloth's named placement surface."""
    from src.simulation_config.poses import compose_pose
    owner, qualified, surface = cloth.get('initial_frame', '').partition('.')
    surface = surface or 'tabletop'
    supports = [s for s in specs if surface in s['asset'].get('surfaces', {})
                and (not qualified or s['name'] == owner)]
    if len(supports) != 1 or len(specs) != 2 or supports[0]['asset']['physics']['body_type'] != 'static':
        raise ValueError('StiffGIPC requires one fixed tabletop and one cloth')
    support = supports[0]
    frames = support['asset']['surfaces']
    nodes = sorted({f['geometry_node'] for f in frames.values()})
    panel = nodes.index(frames[surface]['geometry_node'])
    axes = compose_pose(support['pose_world'], [0., 0., 0., *frames[surface]['quaternion_wxyz']])[3:]
    return StiffGIPCSolverCfg(material=cloth['asset']['material_config'], profile=cloth['asset']['stiffgipc'],
                              support_suffix=f"/{support['name']}/Supports/panel_{panel}",
                              support_orientation_wxyz=tuple(axes))
