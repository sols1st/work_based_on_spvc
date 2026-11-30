"""Paired evaluation of the frozen complete AEBS systems through sustained stop."""
import argparse
from pathlib import Path

import numpy as np
import torch

from Aebs.vision_sls.rollout import rollout
from .aebs_matched_data import write_json
from .aebs_matched_evaluate import native_components, read, sha
from .aebs_matched_robust import fresh_policy

DISTANCE = np.array([13., 14., 15., 15.5, 16.])
SPEED = np.array([1.5, 2., 2.5, 2.75, 3.])
HORIZON = 400


class TerminalApproach(torch.nn.Module):
    """Use the same measured-speed parking feedback on either complete system."""
    def __init__(self, base, scale):
        super().__init__()
        self.base = base
        self.scale = scale
        self.register_buffer('C', base.C.detach().clone())

    def forward_observation(self, observation, speed):
        distance = observation * self.scale
        near_slow = (distance <= 6.8) & (speed <= .5)
        reference = (.90 * (distance - 5.5)).clamp(0., .35)
        parking = ((speed - reference) / .05).clamp(-3., 3.)
        return torch.where(near_slow, parking, self.base.forward_observation(observation, speed))


def scenarios(seed, per_cell):
    rng = np.random.default_rng(seed)
    cell = np.repeat(np.array([(i, j) for i in range(4) for j in range(4)]), per_cell, axis=0)
    low = np.column_stack([DISTANCE[cell[:, 0]], SPEED[cell[:, 1]]])
    high = np.column_stack([DISTANCE[cell[:, 0]+1], SPEED[cell[:, 1]+1]])
    return rng.uniform(low, high), rng.integers(0, 12, len(cell)), cell


def evaluate(actor, images, name, scale, initial, appearance):
    errors = np.full((len(initial), HORIZON), np.nan)
    outcomes = np.empty(len(initial), dtype='U32')
    terminal = np.empty_like(initial)
    steps = np.zeros(len(initial), dtype=int)
    for group in range(12):
        idx = np.flatnonzero(appearance == group)
        if not len(idx):
            continue
        mask = images['appearance'] == group
        steady = np.zeros(len(idx), dtype=int)
        frame = np.zeros(len(idx), dtype=int)

        def stop(index, distance, speed):
            if distance < 5 or (distance <= 6 and speed > .5):
                return 'unsafe'
            steady[index] = steady[index] + 1 if speed <= .05 else 0
            if steady[index] >= 10:
                return 'settled'

        def monitor(active, state, following, action, observation, labels):
            errors[idx[active], frame[active]] = np.abs(observation.astype(float)*scale-state[:, 0])
            frame[active] += 1

        result = rollout(actor, scale, initial[idx], images['distance_m'][mask],
                         images[name][mask]/scale, HORIZON, monitor=monitor, terminal_rule=stop)
        outcomes[idx], terminal[idx], steps[idx] = result['outcomes'], result['terminal_states'], result['steps']
    assert np.isfinite(errors[:, 0]).all() and np.array_equal(np.isfinite(errors).sum(1), steps)
    return dict(initial=initial, appearance=appearance, outcomes=outcomes, terminal_states=terminal,
                steps=steps, error=errors, scores=np.nanmax(errors, axis=1))


def summarize(cal, test, cell):
    settled = test['outcomes'] == 'settled'
    error = np.abs(test['terminal_states'][:, 0] - 5.5)
    rank = int(np.ceil(.95*(len(cal['scores'])+1)))
    radii = dict(first_frame=float(np.sort(cal['error'][:, 0])[rank-1]),
                 trajectory=float(np.sort(cal['scores'])[rank-1]))
    breakdown = []
    for i, j in np.unique(cell, axis=0):
        mask = (cell[:, 0] == i) & (cell[:, 1] == j)
        cal_mask = (cal['cells'] == [i, j]).all(1)
        n_cal = int(cal_mask.sum())
        cell_rank = int(np.ceil(.95*(n_cal+1)))
        cell_q = float(np.sort(cal['scores'][cal_mask])[cell_rank-1]) if cell_rank <= n_cal else None
        breakdown.append(dict(distance_bin=int(i), speed_bin=int(j), n=int(mask.sum()),
            unsafe=int(((test['outcomes'] == 'unsafe') & mask).sum()),
            precise_20cm=int((mask & settled & (error <= .20)).sum()),
            trajectory_q_m=cell_q, calibration_n=n_cal, calibration_rank=cell_rank,
            trajectory_covered=int((test['scores'][mask] <= cell_q).sum()) if cell_q is not None else None))
    return dict(n=len(error), outcomes={v: int((test['outcomes'] == v).sum()) for v in np.unique(test['outcomes'])},
        precise_counts={str(t): int((settled & (error <= t)).sum()) for t in (.10,.20,.30,.50)},
        settled_in_5_to_6_m=int((settled & (error<=.50)).sum()),
        settled_mae_m=float(error[settled].mean()) if settled.any() else None, rank=rank, radius_m=radii,
        test_entire_trajectory_covered={k:int((test['scores']<=q).sum()) for k,q in radii.items()},
        bonferroni_finite_per_step=.05/HORIZON >= 1/(len(cal['scores'])+1), grid=breakdown)


def main(source, output, per_cell, terminal_approach, cnn_observations=None):
    output.mkdir(parents=True, exist_ok=False)
    observed = source/'evaluation/clean_static.npz'
    images = dict(np.load(observed))
    scale = read(source/'data_protocol.json')['train_distance_scale_m']
    own_package = source/'own_synthesis/package'
    native_pair = source/read(source/'synthesis.json')['selected']
    upstream = source/'upstream/Aebs'
    ppo, front, generator = [upstream/p for p in (
        'controller/best_model/best_model.zip','controller/state_net_trained.pth',
        'cGAN/mlp_supervised_ld4/mlp_supervised.pth')]
    native, _, _, gap = native_components(scale, ppo, native_pair, front, generator)
    actor = fresh_policy(ppo, scale)
    actor.load_state_dict(torch.load(own_package/'policy.pt', map_location='cpu', weights_only=False)['state_dict'])
    seeds = [2026112953, 2026112954] if terminal_approach else [2026112951, 2026112952]
    panel = {'calibration': scenarios(seeds[0],per_cell), 'test': scenarios(seeds[1],2*per_cell)}
    files = [observed,native_pair,own_package/'policy.pt',own_package/'observation.pt',ppo,front,generator]
    systems = [('ours',actor),('spvc',native)]
    if terminal_approach:
        systems += [('ours_shared_terminal',TerminalApproach(actor,scale)),
                    ('spvc_shared_terminal',TerminalApproach(native,scale))]
    if cnn_observations is not None:
        with np.load(cnn_observations) as cnn:
            if not (np.array_equal(cnn['files'],images['files']) and
                    np.array_equal(cnn['distance_m'],images['distance_m'])):
                raise ValueError('CNN predictions do not match the frozen RGB bank')
            if cnn['cnn_m'].shape != images['ours'].shape or not np.isfinite(cnn['cnn_m']).all():
                raise ValueError('invalid CNN predictions')
            images['cnn'] = cnn['cnn_m']
        files.append(cnn_observations)
        systems.append(('cnn',actor))
        if terminal_approach:
            systems.append(('cnn_shared_terminal',TerminalApproach(actor,scale)))
    write_json(output/'protocol.json', dict(sources={str(p):sha(p) for p in files},
        scenario_seeds=seeds, camera='frozen CARLA holdout nearest-distance replay',
        shared_terminal_approach=terminal_approach, arm_names=[name for name,_ in systems],
        terminal_feedback='if estimated d <= 6.8 and v <= 0.5, track speed clip(0.9*(d_est-5.5),0,0.35)',
        dt=.05,horizon=HORIZON,target_m=5.5,settle_steps=10,settle_speed_mps=.05,
        unsafe='d < 5 or (d <= 6 and speed > 0.5)',native_adapter_max_error=gap,
        distance_edges_m=DISTANCE.tolist(),speed_edges_mps=SPEED.tolist(),
        calibration_per_cell=per_cell,test_per_cell=2*per_cell,
        scope='continuation task; existing stopped-event certificate does not cover it',
        frame_cp='one first frame per calibration episode; pooled radii descriptive; formal per-cell trajectory ranks'))
    results = {}
    for name, model in systems:
        runs = {}
        for phase, (initial, appearance, cell) in panel.items():
            frontend = name.split('_shared_terminal', 1)[0]
            runs[phase] = evaluate(model,images,frontend,scale,initial,appearance)
            runs[phase]['cells'] = cell
            np.savez_compressed(output/f'{name}_{phase}.npz',**runs[phase])
        results[name] = summarize(runs['calibration'],runs['test'],panel['test'][2])
        print(name,results[name]['outcomes'],results[name]['precise_counts'],flush=True)
    write_json(output/'summary.json',results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--per-cell',type=int,default=40)
    parser.add_argument('--terminal-approach',action='store_true')
    parser.add_argument('--cnn-observations',type=Path)
    args = parser.parse_args()
    if args.per_cell < 1:
        parser.error('--per-cell must be positive')
    torch.set_num_threads(2)
    main(args.source,args.output,args.per_cell,args.terminal_approach,args.cnn_observations)
