"""Score matched gripper contact replays and whole real-command trajectories."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from real_eval_trial import PARTS, PROFILES
from score_real_eval_trial import rmse
from score_tcp_pose import errors


def boundary_data(trace, start, end, side, sim=None, sample_input=None):
    part = 'astribot_gripper_' + side
    us, vs, data, seals = [], [], [], []
    initial = None
    positions = sim['position'] if sim is not None else None
    with trace.open() as handle:
        metadata, diagnostic = [json.loads(next(handle)) for _ in range(2)]
        settings = diagnostic['controls'][f'gripper_{side}_control']
        scale = metadata['resolved_config']['sections']['robot']['grippers'][side]['radians_per_percent']
        filters = diagnostic['filter_paths']
        seal_task = any(name.endswith('/wooden_seal') for name in filters)
        object_names = (['wooden_seal','green_left','blue','green_right'] if seal_task
                        else ['hammer','cover_left','block','cover_right'])
        object_id, = [i for i, name in enumerate(filters) if name.endswith('/' + object_names[0])]
        for line in handle:
            r = json.loads(line)
            step = r.get('step_id', -1)
            if step < start or step > end:
                continue
            if r['event'] == 'command' and step > start:
                if step != start + len(us) + 1:
                    raise ValueError(f'{trace}: command boundaries')
                c = r['commands']
                us.append(np.concatenate([c['astribot_' + p]['position'] for p in PARTS[1:]]))
                vs.append(np.concatenate([c['astribot_' + p]['velocity'] for p in PARTS[1:]]))
            if r['event'] != 'state':
                continue
            d = r['diagnostics']
            j = d['joints']
            q = np.concatenate([r['joints']['astribot_' + p]['position'] for p in PARTS])
            if positions is not None and not np.array_equal(q, positions[step]):
                raise ValueError(f'{trace}: state {step}')
            if step == start:
                initial = np.concatenate([j['position'], j['velocity'], j['position_target'], j['velocity_target'],
                                          *[r['objects'][key]['pose_world'] for key in sorted(r['objects'])],
                                          *[d['objects'][key][7:] for key in sorted(d['objects'])]])
                idx = d['joint_names'].index(part + '_joint_L1')
                continue
            if step != start + len(data) + 1:
                raise ValueError(f'{trace}: state boundaries')
            normal_force = 0.
            for name, contact in d['contacts'].items():
                if part in name:
                    if contact['status'] != 'ok' or contact.get('possibly_truncated'):
                        raise ValueError(f'{trace}: incomplete contact data')
                    normal_force += sum(pair['normal_force_sum_n'] for pair in contact['pairs']
                                        if pair['filter_index'] == object_id)
            data.append([r['joints'][part]['position'][0], -j['position_target'][idx] / scale,
                         abs(j['implicit_pd_estimate'][idx]), normal_force])
            seals.append([r['objects'][k]['pose_world'][:3] for k in object_names])
    if len(us) != end - start or len(data) != len(us):
        raise ValueError(f'{trace}: incomplete run')
    u, v = np.array(us), np.array(vs)
    if sim is not None and not (np.array_equal(u, sim['command']) and np.array_equal(u, sample_input['command'][:, 3:])):
        raise ValueError(f'{trace}: input mismatch')
    if sample_input is not None and 'recorded_velocity' in sample_input:
        np.testing.assert_allclose(v, sample_input['recorded_velocity'], rtol=0., atol=1e-10)
    return settings, initial, u, v, np.array(data), np.array(seals), diagnostic, metadata


def event_metrics(steps, x, settings, u):
    m = (steps >= 3570) & (steps <= 3629)
    if m.sum() != 60 or np.max(np.diff(u[m, 19])) > 1e-9:
        raise ValueError('Incomplete or non-monotone incident window')
    q, target, torque, force = x[m].T
    return dict(overopen_pp=max(0., -q.min()), rebound_pp=max(q - np.minimum.accumulate(q)),
                tracking_rmse_pp=rmse(q-target), capped_steps=int(sum(torque >= settings['effort_limit'] - 1e-4)),
                contact_steps=int(sum(force > .1)), peak_contact_N=force.max(),
                interval_overopen_pp=max(0., -x[:, 0].min()))


def real_metrics(u, x, ref, seals, real):
    grip = u[:, 11]
    opening = (grip >= 20) & (grip < 70) & (grip - grip[np.maximum(0, np.arange(len(grip))-10)] < -2)
    # Descending threshold is measured only after the first commanded closure.
    close = np.flatnonzero(grip >= 70)[0]
    def threshold(q):
        indices = np.flatnonzero(q[close:] <= 40)
        return float(close+indices[0]+1) if indices.size else np.nan
    z = seals[:, 0, 2]
    return dict(left_rmse_pp=rmse(x[:, 0]-ref), left_open_rmse_pp=rmse(x[opening, 0]-ref[opening]),
                first_release_lag_ms=10*(threshold(x[:, 0])-threshold(ref)),
                full_overopen_pp=max(0., -x[:, 0].min()), right_rmse_pp=rmse(real[:, 1]-real[:, 0]),
                blue_at_14s_mm=1000*np.linalg.norm(seals[1399, 0, :2]-seals[1399, 2, :2]),
                final_home_mm=1000*np.linalg.norm(seals[-1, 0, :2]-seals[-1, 1, :2]),
                final_z_minus_home_mm=1000*(z[-1]-seals[-1, 1, 2]),
                peak_lift_mm=1000*(z.max()-z[0]))


def write_csv(path, records):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def score(root):
    event, real_rows, evidence = [], [], []
    hammer_rows = []
    arrays = {}
    for group, case in [('incident','seal05'),('incident_late','seal05'),('real','seal00'),('real','seal02'),
                        ('real','hammer00')]:
        folder = root/group/case
        source = np.load(folder/'real.npz')
        is_real = group == 'real'
        start, n = 0, len(source['command'])
        steps = np.arange(1,n+1)
        archived_init = None
        if not is_real:
            point = json.loads((folder/'checkpoint.json').read_text())
            start = point['start']
            steps += start
            settings, archived_init, u, _, x, _, _, _ = boundary_data(Path(point['source']), start, start+n, 'right')
            event.append(dict(sample=group,case=case,profile='archived',**event_metrics(steps,x,settings,u)))
            arrays[group+'_archived'] = x
        reference = None
        for name in PROFILES:
            if not name.startswith('grip_e'):
                continue
            trial = folder/name
            if case == 'hammer00' and not trial.exists():
                continue
            trace, = (trial/'physics').glob('run-*/episode-*/steps.jsonl')
            with np.load(trial/'result.npz') as sim:
                setting, init, u, v, x, seals, diag, meta = boundary_data(trace, 0, n, 'left' if is_real else 'right',
                                                                          sim, source)
                cap_fraction = float(np.mean(x[:, 2] >= setting['effort_limit']-1e-4))
                uq = hashlib.sha256(u.astype('<f8').tobytes()).hexdigest()
                vq = hashlib.sha256(v.astype('<f8').tobytes()).hexdigest()
                for side in ('left','right'):
                    ctl = diag['controls'][f'gripper_{side}_control']
                    assert ctl['stiffness'] == 90 and ctl['velocity_limit_sim'] == 10
                    for k,val in PROFILES[name][f'gripper_{side}_control'].items():
                        assert ctl[k] == val
                sections = meta['resolved_config']['sections']
                sections.pop('output'); sections.pop('name')
                for side in ('left','right'):
                    sections['robot']['simulation_overrides'].pop(f'gripper_{side}_control')
                    for field in ('damping','effort_limit'):
                        diag['controls'][f'gripper_{side}_control'].pop(field)
                ctx = hashlib.sha256(json.dumps([sections,diag['controls']],sort_keys=True).encode()).hexdigest()
                if reference is None:
                    reference = init, uq, vq, ctx
                delta = float(np.max(np.abs(init-reference[0])))
                if delta > .00001 or (uq,vq,ctx) != reference[1:]:
                    raise ValueError((trial,delta,'different initial state, commands or config'))
                archived_delta = float(np.max(np.abs(init-archived_init))) if archived_init is not None else None
                if archived_delta is not None and archived_delta > .00001:
                    raise ValueError((trial, archived_delta, 'different starting state from archived snapshot'))
                evidence.append(dict(sample=group,case=case,profile=name,steps=n,reset_max_abs=delta,
                                     archived_reset_max_abs=archived_delta,
                                     pos_sha256=uq,vel_sha256=vq,matched_configuration=ctx))
                arrays[group+'_'+case+'_'+name] = x
                if case == 'hammer00':
                    ref = source['position'][1:]
                    z, angle = errors(sim['position'][1:], ref, 'left')
                    w = (steps >= 2000) & (steps <= 2600)
                    hammer_rows.append(dict(case=case,profile=name,left_rmse_pp=rmse(x[:,0]-ref[:,14]),
                                            grasp_rmse_pp=rmse((x[:,0]-ref[:,14])[w]),
                                            grasp_z_rmse_mm=rmse(z[w,2]), grasp_angle_rmse_deg=rmse(angle[w]),
                                            hammer_lift_mm=1000*(seals[:,0,2].max()-seals[0,0,2])))
                elif is_real:
                    right = np.c_[source['position'][1:,22],sim['position'][1:,22]]
                    real_rows.append(dict(case=case,profile=name,**real_metrics(u,x,source['position'][1:,14],seals,right)))
                    real_rows[-1]['left_estimate_capped_fraction'] = cap_fraction
                else:
                    event.append(dict(sample=group,case=case,profile=name,
                                      **event_metrics(steps,x,PROFILES[name]['gripper_right_control'],u)))
        source.close()
    write_csv(root/'incident_metrics.csv',event)
    write_csv(root/'real_metrics.csv',real_rows)
    if len(hammer_rows) < 2:
        raise ValueError('Need baseline and candidate hammer runs')
    write_csv(root/'hammer_transfer.csv',hammer_rows)
    write_csv(root/'verified_runs.csv',evidence)
    np.savez_compressed(root/'traces.npz',**arrays)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    score(parser.parse_args().root)
