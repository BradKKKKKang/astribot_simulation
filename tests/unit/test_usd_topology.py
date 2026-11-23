"""Physical cloth connectivity survives rendering seams, hem thickness and close opposing walls."""
import numpy as np
import pytest

from src.sim_assets_tools.simulation_mesh import centerline, surface, triangle_topology


def panel(hole=False):
    points = np.array([[x*.02, y*.02, 0.] for y in range(6) for x in range(5)])
    faces = []
    for y in range(5):
        for x in range(4):
            if hole and x in (1,2) and y == 3:
                continue
            a = 5*y + x
            faces.extend([[a, a+1, a+6], [a, a+6, a+5]])
    ids, faces = np.unique(faces, return_inverse=True)
    return points[ids], faces.reshape(-1,3)


def thicken(p, f, gap=.0002):
    normals, areas, _ = triangle_topology(p, f)
    n = np.zeros_like(p)
    for col in f.T:
        np.add.at(n, col, normals*areas[:,None])
    n /= np.linalg.norm(n, axis=1)[:,None]
    outer = np.concatenate((p+n*gap/2, p-n*gap/2))
    tris = [*f, *(f[:,::-1]+len(p))]
    edges = [(a,b) for tri in f for a,b in zip(tri,np.roll(tri,-1))]
    directed = set(edges)
    for a,b in edges:
        if (b,a) not in directed:
            tris.extend([[b,a,a+len(p)], [b,a+len(p),b+len(p)]])
    return outer,np.array(tris)


def bag():
    front, f = panel(hole=True)
    p = np.concatenate([front, front+[0,0,.008]])
    faces = [*f[:,::-1], *(f+len(front))]
    # Stitch the front and back along the sides and bottom. The mouth and
    # handle cutouts on both walls remain separate boundary loops.
    for a,b in [(a,b) for t in f for a,b in zip(t,np.roll(t,-1))]:
        edge = front[[a,b]]
        if (np.all(edge[:,0] == 0) or np.all(edge[:,0] == .08) or np.all(edge[:,1] == 0)):
            faces.extend([[a,b,b+len(front)], [a,b+len(front),a+len(front)]])
    return p, np.array(faces)


@pytest.mark.parametrize('shape', ['flat','thick','fold','bag'])
def test_cloth_wall_topology(shape):
    p,f = bag() if shape=='bag' else panel()
    if shape=='fold':
        folded = p[:,0] > .04
        p[folded,0] = .08-p[folded,0]
        p[folded,2] = .0005
    v,tri = thicken(p,f) if shape in ('thick','bag') else (p,f)
    clean, faces = surface([{'node':'wall','vertices':v,'faces':tri}],
                           {'method':'auto','max_skin_gap_m':.001,'weld_seams':False})
    _,_,rim = triangle_topology(clean,faces)
    assert len(faces)==len(f) and len(clean)==len(p)
    assert len(rim)==len(triangle_topology(p,f)[2])
    from scipy.spatial import cKDTree
    d,idx = cKDTree(p).query(clean)
    assert max(d)<1e-7 and len(set(idx))==len(p)
    assert set(map(tuple,np.sort(idx[faces],axis=1)))==set(map(tuple,np.sort(f,axis=1)))


def test_ambiguous_solid_cannot_be_collapsed_by_distance_alone():
    p,f = panel()
    v,tri = thicken(p,f,.02)
    with pytest.raises(ValueError, match='coverage|sidewalls'):
        surface([{'node':'wall','vertices':v,'faces':tri}],{'max_skin_gap_m':.001})


def test_open_ordered_cable():
    p=np.array([[0,0,0],[1,0,0],[2,0,0]])
    source=[{'vertices':p,'faces':np.array([[0,1,2]])}]
    assert len(centerline(source,{'centerline_m':p,'diameter_m':.01})[0])==3
    for bad in (p[[0,1,0]],p[[0,0,1]],p+3):
        with pytest.raises(ValueError):
            centerline(source,{'centerline_m':bad,'diameter_m':.01})


def test_uv_boundary_welding_keeps_exactly_overlapping_cloth_panels():
    p, f = panel()
    split = [{'node': 'cloth', 'vertices': p[tri], 'faces': np.array([[0, 1, 2]])} for tri in f]
    clean, triangles = surface(split, {})
    assert len(clean) == len(p) and len(triangles) == len(f)
    overlapping = [{'node': 'panel', 'vertices': p, 'faces': side} for side in (f, f[:, ::-1])]
    clean, triangles = surface(overlapping, {})
    assert len(clean) == 2 * len(p) and len(triangles) == 2 * len(f)


def test_bow_tie_vertex_is_not_a_material_seam():
    with pytest.raises(ValueError, match='non-manifold simulation vertex'):
        triangle_topology(np.array([[0,0,0], [1,0,0], [0,1,0], [-1,0,0], [0,-1,0]]),
                          np.array([[0,1,2], [0,3,4]]))


def test_marked_cable_orders_segments_and_rejects_branch():
    from src.sim_assets_tools.simulation_mesh import ordered_line
    line = np.array([[0,0,0], [1,0,0], [2,0,0], [3,0,0]])
    ordered = ordered_line(line[[[1,2], [3,2], [0,1]]])
    assert np.array_equal(ordered, line) or np.array_equal(ordered[::-1], line)
    with pytest.raises(ValueError, match='unbranched'):
        ordered_line(line[[[0,1], [1,2], [1,3]]])


def test_reflected_nested_transform_bakes_origin_winding_and_inverse_transpose(tmp_path):
    import json
    import struct
    from src.simulation_config.glb_geometry import read_glb
    vertices = np.array([[1,1,0], [2,1,1], [1,2,1]], dtype='<f4')
    normal = np.cross(vertices[1]-vertices[0], vertices[2]-vertices[0])
    normal /= np.linalg.norm(normal)
    blob = vertices.tobytes() + np.tile(normal, (3,1)).tobytes()
    doc = {'asset': {'version': '2.0'}, 'buffers': [{'byteLength': len(blob)}],
           'bufferViews': [{'buffer': 0, 'byteOffset': i*36, 'byteLength': 36} for i in range(2)],
           'accessors': [{'bufferView': i, 'componentType':5126, 'count':3, 'type':'VEC3'} for i in range(2)],
           'meshes':[{'primitives':[{'attributes':{'POSITION':0, 'NORMAL':1}}]}],
           'nodes':[{'translation':[4,-3,2], 'children':[1]}, {'scale':[-2,3,1], 'mesh':0}],
           'scenes':[{'nodes':[0]}], 'scene':0}
    header = json.dumps(doc).encode()
    header += b' ' * (-len(header) % 4)
    path = tmp_path / 'mirror.glb'
    path.write_bytes(struct.pack('<4sII', b'glTF', 2, 28+len(header)+len(blob))
                     + struct.pack('<II', len(header), 0x4e4f534a) + header
                     + struct.pack('<II', len(blob), 0x004e4942) + blob)
    correction = np.eye(4)
    correction[:3,:3] = [[.01,0,0], [0,0,-.01], [0,.01,0]]
    mesh = read_glb(path, root_transform=correction)['primitives'][0]
    expected = (vertices * [-2,3,1] + [4,-3,2]) @ correction[:3,:3].T
    np.testing.assert_allclose(mesh['vertices'], expected)
    np.testing.assert_array_equal(mesh['faces'], [[2,1,0]])
    a,b,c = expected[mesh['faces'][0]]
    world_normal = np.cross(b-a, c-a)
    np.testing.assert_allclose(mesh['attributes']['NORMAL'], np.tile(world_normal/np.linalg.norm(world_normal),(3,1)))
