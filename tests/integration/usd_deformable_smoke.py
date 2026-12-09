"""Build test fixtures and exercise native contact, deformation and state reset without ROS."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

from src.simulation_config.asset_catalog import ASSET_PRESETS, catalog, select_asset
from src.simulation_config.robot_profile import ROOT


def prepare(out):
    import trimesh
    from src.sim_assets_tools.build_usd import build
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError('prepare requires an empty fixture directory')
    cube = trimesh.creation.box(extents=[.08, .06, .06])
    length, radius = .18, .004
    line = [[x,0,0] for x in np.linspace(-length/2,length/2,10)]
    tube = trimesh.creation.cylinder(radius=radius, segment=[line[0],line[-1]])
    bulk = json.loads((ROOT/'config/assets/wanjuxiong.json').read_text())['deformable']['variants']['default']
    for name, obj, kind, geometry, material in [
        ('block',cube,'volume',{'cell_size_m':.012},dict(bulk, youngs_modulus_pa=5000)),
        ('cord',tube,'cable',{'centerline_m':line,'diameter_m':2*radius},
         {'stretch_pa':3e8,'bend_pa':2e7,'density_kg_m3':500})]:
        glb = out/(name+'.glb')
        obj.export(glb)
        cfg = out/(name+'.json')
        cfg.write_text(json.dumps({'name':name, 'source':{'path':glb.name,'sha256':sha256(glb.read_bytes()).hexdigest()},
            'source_transform':{'scale':[1,1,1],'quaternion_wxyz':[1,0,0,0]}, 'geometry':{kind:geometry},
            'deformable':{'kind':kind,'variants':{'default':material}}}))
        build(argparse.Namespace(config=cfg, asset=None, output=out/'usd', deformable=None, geometry=None, variant=None))
        glb.unlink()  # All subsequent loading and resetting must work from this USD generation.
    # Rebuild a single material without either source and then fail a build.
    # The active generation and untouched geometry stay readable, while obsolete generations are pruned.
    geometry = out/'usd/block_geom.usd'
    original_stat = geometry.stat()
    before = sha256(geometry.read_bytes()).hexdigest()
    material = dict(bulk, youngs_modulus_pa=2500)
    delta = {'name':'block', 'deformable':{'kind':'volume', 'variants':{'soft':material}}}
    config = out/'material.json'
    config.write_text(json.dumps(delta))
    args = argparse.Namespace(config=config, asset=None, output=out/'usd', deformable=None, geometry=geometry, variant='soft')
    build(args)
    assert os.path.samestat(original_stat, geometry.stat()) and sha256(geometry.read_bytes()).hexdigest() == before
    assert len(list((out/'usd'/'.versions').iterdir())) == 1
    snapshot, assets = catalog(out/'usd')
    assert set(assets['block']['physics']) == {'default', 'soft'}
    assert set(assets['block']['physics']['soft']) == set(ASSET_PRESETS)
    material['density_kg_m3'] = -1
    config.write_text(json.dumps(delta))
    try:
        build(args)
    except ValueError as exc:
        assert 'density_kg_m3' in str(exc)
    else:
        raise AssertionError('invalid variant replaced a valid catalog')
    assert catalog(out/'usd')[0] == snapshot and os.path.samestat(original_stat, geometry.stat())
    print('PASS source-free physics build, geometry identity, atomic rollback', flush=True)


def run(out, preset, specs, physics):
    import isaaclab.sim as sim
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from src.simulation_config.isaac_scene_objects import attach_scene_objects, reset_scene_objects, read_scene_object_states
    ctx = sim.SimulationContext(sim.SimulationCfg(physics=physics, device='cuda:0', dt=1/240))
    cfg = InteractiveSceneCfg(num_envs=1, env_spacing=2., filter_collisions=False)
    cfg.floor = AssetBaseCfg(prim_path='/World/Ground',spawn=sim.GroundPlaneCfg())
    entries = attach_scene_objects(cfg, specs)
    scene = InteractiveScene(cfg)
    ctx.reset()
    scene.update(0)
    reset_scene_objects(scene,entries)
    start = read_scene_object_states(scene,entries)
    peak = 0.
    for step in range(150):
        scene.write_data_to_sim()
        ctx.step(render=False)
        scene.update(1/240)
        state = read_scene_object_states(scene,entries)
        peak = max(peak,state['block']['deformation_rms_m'])
        assert np.isfinite(state['block']['pose_world']).all()
        if 'cord' in state:
            assert np.isfinite(state['cord']['segment_poses_xyzw']).all()
    z = state['block']['simulation_bounds_world']['min'][2]
    assert -.01 < z < .02 and peak > .00005, (z,peak)
    if 'cord' in state:
        height = np.asarray(state['cord']['segment_poses_xyzw'])[:,2]
        assert min(height)>-.01 and max(height)<.025, height
    targets = {s['name']:{'pose_world':[.1+i*.3,.1,.35,2**-.5,0,0,2**-.5]} for i,s in enumerate(specs)}
    reset_scene_objects(scene,entries,sampled=targets)
    scene.update(0)
    restored = read_scene_object_states(scene,entries)
    np.testing.assert_allclose(restored['block']['pose_world'][:3],targets['block']['pose_world'][:3],atol=1e-4)
    if 'cord' in restored:
        pos = np.asarray(restored['cord']['segment_poses_xyzw'])[:,:3]
        assert np.ptp(pos[:,1]) > .14 and np.max(abs(pos[:,2]-.35)) < 1e-4
    print('PASS',preset,'fixtures',list(start),'peak deformation RMS (m)',peak,'settled min z (m)',z,flush=True)


def run_s1_cable(out):
    import os
    from src.simulation_config.experiment_config import resolve_experiment
    from src.simulation_config.scene_profile import build_experiment_simulation_config
    from src.astribot_envs.astribot_isaaclab_env import AstribotIsaacLabEnv
    if os.getenv('ROS_LOCALHOST_ONLY') != '1' or os.getenv('ROS_DOMAIN_ID') not in ('185','186'):
        raise RuntimeError('Use an isolated localhost test domain 185 or 186')
    cfg = build_experiment_simulation_config(resolve_experiment(ROOT/'config/experiments/evaluation/navy_towel.yaml'))
    cfg.update(physics_preset='newton', task_reset=None, task_scene=None, mode='rgb_array',
               camera_names=[], managed_evaluation=True)
    table = next(s for s in cfg['scene_objects'] if s['name'] == 'table')
    table['asset'] = select_asset(catalog(), {'id':'white_table'}, 'newton', [1,1,1])
    cable = select_asset(catalog(out/'usd'), {'id':'cord'}, 'newton', [1,1,1])
    cfg['scene_objects'] = [table, {'name':'cord', 'asset':cable, 'scale':[1,1,1],
                                    'pose_world':[.62,0,.84,1,0,0,0]}]
    env = AstribotIsaacLabEnv(cfg)
    env.reset(seed=19)
    for _ in range(60):
        env.managed_step({})
    def segment_heights():
        state = env.evaluation_state()['objects']['cord']
        return np.asarray(state['segment_poses_xyzw'])[:,2]
    heights = segment_heights()
    assert np.all((heights > .745) & (heights < .77)), heights
    env.reset(seed=19)
    np.testing.assert_allclose(segment_heights(), .84, atol=.001)
    print('PASS coupled S1 cable settled on table, height range (m)', heights.min(), heights.max(), flush=True)
    env.close()


def main():
    from isaaclab.app import launch_simulation
    from isaaclab_newton.physics import NewtonCfg
    from src.simulation_config.physics_preset import physics_config
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['prepare', 's1_cable', 'newton', 'newton_vbd'])
    p.add_argument('directory',type=Path)
    args = p.parse_args()
    out = args.directory.resolve()
    if args.mode == 's1_cable':
        run_s1_cable(out)
        return
    if args.mode == 'prepare':
        with launch_simulation(NewtonCfg(), {'headless':True,'visualizer':[],'require_kit':True}):
            prepare(out)
        return
    names = ['block','cord'] if args.mode in ('newton', 'newton_vbd') else ['block']
    specs = [{'name':name,'asset':select_asset(catalog(out/'usd'),{'id':name},args.mode,[1,1,1]),
              'scale':[1,1,1],'pose_world':[i*.3,0,.24,1,0,0,0]} for i,name in enumerate(names)]
    physics = physics_config(args.mode,specs,robot=False)
    with launch_simulation(physics, {'headless':True,'visualizer':[],'require_kit':True}) as resolved:
        run(out,args.mode,specs,resolved)


if __name__ == '__main__':
    main()
