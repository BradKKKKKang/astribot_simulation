"""Read-only cloth telemetry sampled at the managed 100 Hz feedback boundary."""
import json

import numpy as np


class TowelReplayDiagnostics:
    def __init__(self, env, directory):
        from pxr import Usd

        self.body = env.scene[env.scene_object_keys['deformable']['towel']['key']]
        asset = next(item['asset'] for item in env.scene_object_specs if item['name'] == 'towel')
        stage = Usd.Stage.Open(asset['geometry_path'])
        mesh = stage.GetPrimAtPath('/Asset/Simulation')
        np.savez(directory / 'topology.npz',
                 faces=np.array(mesh.GetAttribute('faceVertexIndices').Get()).reshape(-1, 3),
                 rest=np.array(mesh.GetAttribute('points').Get()))
        self.path = directory / 'vertices.f32'
        self.path.touch(exist_ok=False)
        self.solver = None
        if env.physics_preset == 'newton_stiffgipc':
            from isaaclab_newton.physics import NewtonManager
            self.solver = NewtonManager._solver.solver('soft')
        self.offset = 0
        self.metadata = dict(status='ok', preset=env.physics_preset, shape=list(self.body.data.nodal_pos_w.torch[0].shape),
                             usd_sha256=asset['sha256'], geometry_sha256=asset['geometry_sha256'],
                             material=asset['material_config'], stiffgipc=asset.get('stiffgipc'))
        if env.physics_preset in ('newton', 'newton_vbd'):
            from isaaclab_newton.physics import NewtonManager
            self.metadata['cuda_graph_configured'] = env.physics_config.use_cuda_graph
            self.newton_manager = NewtonManager
        (directory / 'towel.json').write_text(json.dumps(self.metadata, indent=2))

    def sample(self, reset=False):
        points = self.body.data.nodal_pos_w.torch[0].cpu().numpy().astype('<f4', copy=False)
        with self.path.open('ab') as stream:
            points.tofile(stream)
        data = {'status': 'ok'}
        if hasattr(self, 'newton_manager'):
            data['cuda_graph_captured'] = self.newton_manager._graph is not None
        if self.solver is not None and self.solver.engine is not None:
            if not reset:
                data.update(newton_iterations=self.solver.iterations[self.offset:], newton_cap=self.solver.newton_cap,
                            max_jaw_tracking_error_m=self.solver.max_jaw_error)
            self.offset = len(self.solver.iterations)
        return data
