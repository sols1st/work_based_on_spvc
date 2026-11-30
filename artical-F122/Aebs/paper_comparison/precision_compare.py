"""Common precision endpoints on paired AEBS, straight-lane and curve rollouts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import multiprocessing
from pathlib import Path

import numpy as np
import torch

from Aebs.curve_braking import plant as curve
from Aebs.curve_braking.vision import render as render_curve
from Aebs.vision_sls.rollout import rollout
from . import lane_matched_evaluate as lane
from . import precision_adapters as adapters


REFS = {
    'aebs': {
        'own': 'journal_nov29/aebs_shared/ours_shared_terminal_test.npz',
        'spvc': 'journal_nov29/aebs_shared/spvc_shared_terminal_test.npz',
        'own_no_parking': 'journal_nov29/aebs_shared/ours_test.npz',
        'spvc_no_parking': 'journal_nov29/aebs_shared/spvc_test.npz',
        'rgb_cnn': 'journal_nov29/aebs_cnn_pair/cnn_shared_terminal_test.npz',
    },
    'lane': {
        'own': 'lane_matched_complete_20261125/own_certificate_repair_verified/fresh_paired/own_repaired_test.npz',
        'spvt': 'lane_matched_complete_20261125/own_certificate_repair_verified/fresh_paired/spvt_test.npz',
        'spvt_safety': 'journal_nov29/lane/evaluation_native/spvt_test.npz',
        'own_no_repair': 'lane_matched_complete_20261125/own_certificate_repair_verified/fresh_paired/own_original_test.npz',
    },
}
OVERLAY = {'aebs': ('spvt', 'spvt_parking'), 'lane': ('spvc',),
           'curve': ('own', 'own_original', 'spvc', 'spvt')}
TOLERANCES_CM = {'aebs': [3, 5, 8, 10, 20, 50], 'lane': [3, 5, 6, 8, 10, 15, 20],
                 'curve': [5, 10, 20, 30, 40, 60]}


class AebsImagePolicy(torch.nn.Module):
    """The replay lookup passes an integer image ID instead of a distance."""
    def __init__(self, actor, images, head, scale):
        super().__init__()
        self.actor = actor
        self.head = head
        self.scale = scale
        self.register_buffer('images', torch.tensor(images).float() / 127.5 - 1)
        self.register_buffer('C', torch.zeros(1))  # rollout device convention

    def forward_observation(self, image_id, speed):
        picture = self.images[image_id.flatten().long()]
        base = self.actor(torch.cat((picture, speed / 3), 1)) * 3
        if self.head is None:
            return base
        distance = self.head(picture) * self.scale
        # Exactly the same physical rule as aebs_journal_stop.TerminalApproach.
        near_slow = (distance <= 6.8) & (speed <= .5)
        ref_speed = (.90 * (distance - 5.5)).clamp(0., .35)
        return torch.where(near_slow, ((speed - ref_speed) / .05).clamp(-3., 3.), base)


def aebs_rollout(actor, source, reference, head=None):
    with np.load(source / 'manifest.npz') as manifest, np.load(reference) as ref:
        holdout = manifest['split'] == 'holdout'
        files = manifest['files'][holdout]
        distance = manifest['distance_m'][holdout]
        groups = manifest['appearance'][holdout]
        initial, appearance, cells = ref['initial'], ref['appearance'], ref['cells']
    config = json.loads((source / 'data_protocol.json').read_text())
    scale, camera_root = config['train_distance_scale_m'], Path(config['source'])
    with np.load(source / 'evaluation/clean_static.npz') as observed:
        if not (np.array_equal(files, observed['files']) and np.array_equal(distance, observed['distance_m'])):
            raise ValueError('the adaptation and the archived paired runs must query the same frozen image bank')
    outcomes = np.empty(len(initial), dtype='U32')
    terminal = np.empty_like(initial)
    steps = np.empty(len(initial), dtype=int)
    with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context('spawn')) as pool:
        gray_bank = np.stack(list(pool.map(partial(adapters.open_gray, size=(16, 8)),
                                           (camera_root / f for f in files), chunksize=64)))
    for group in np.unique(appearance):
        idx = np.flatnonzero(appearance == group)
        mask = groups == group
        policy = AebsImagePolicy(actor, gray_bank[mask], head, scale)
        steady = np.zeros(len(idx), dtype=int)

        def stop(sample, d, v):
            if d < 5 or (d <= 6 and v > .5):
                return 'unsafe'
            steady[sample] = steady[sample] + 1 if v <= .05 else 0
            if steady[sample] >= 10:
                return 'settled'

        result = rollout(policy, scale, initial[idx], distance[mask], np.arange(int(mask.sum())),
                         400, terminal_rule=stop)
        outcomes[idx], terminal[idx], steps[idx] = result['outcomes'], result['terminal_states'], result['steps']
    return dict(initial=initial, appearance=appearance, cells=cells, outcomes=outcomes,
                terminal_states=terminal, steps=steps)


class LaneImagePolicy:
    def __init__(self, head, actor):
        self.head = head
        self.actor = actor

    def __call__(self, images, states):
        gray = np.stack([adapters.gray(im, (32, 32)) for im in images])
        current = self.head(torch.tensor(gray).float() / 127.5 - 1)
        exact = torch.stack((states[:, 0] / 85, torch.deg2rad(states[:, 1]) / .30), 1)
        action, nominal = self.actor(current).flatten(), self.actor(exact).flatten()
        return action, (action - nominal) * 30, current - exact


@torch.inference_mode()
def curve_rollout(method, head, actor, initial, kappa):
    x = initial.copy()
    states, actions = [x.copy()], []
    size = (32, 32) if head is not None else (16, 8)
    for _ in range(curve.HORIZON):
        pictures = np.stack([adapters.gray(render_curve(s, k), size) for s, k in zip(x, kappa)])
        gray = torch.tensor(pictures).float() / 127.5 - 1
        sensed = torch.tensor(np.column_stack((x[:, 3] / 2.6, x[:, 4] / .07, kappa / .02)),
                              dtype=torch.float32)
        obs = head(gray) if method == 'spvc' else gray
        u = actor(torch.cat((obs, sensed), dim=1)).numpy() * np.array([3.5, .16])
        actions.append(u)
        x = curve.step(x, kappa, u)
        states.append(x.copy())
    return dict(states=np.stack(states, axis=1), actions=np.stack(actions, axis=1), kappas=kappa)


def eval_transfer(task, source, ref, dest, upstream, method):
    base = 'spvt' if method == 'spvt_parking' else method
    head, actor = adapters.load(task, base, dest / base, upstream)
    head_weights = None
    if task == 'aebs':
        if method == 'spvt_parking':
            head_weights = dest / method / 'parking_head.pt'
            head = adapters.parking_head().eval().requires_grad_(False)
            head.load_state_dict(torch.load(head_weights, map_location='cpu', weights_only=True))
        data = aebs_rollout(actor, source, ref, head)
    elif task == 'lane':
        with np.load(ref) as archived:
            initial = archived['states'][:, 0]
        with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context('spawn')) as pool:
            data = lane.collect(LaneImagePolicy(head, actor), initial, pool, 8, 100, 'spvc_transfer')
    else:
        with np.load(ref) as archived:
            data = curve_rollout(method, head, actor, archived['states'][:, 0], archived['kappas'])
    np.savez_compressed(dest / method / 'test.npz', **data)
    adapters.write(dest / method / 'evaluation.json', dict(reference=adapters.sha(ref),
                   weights=adapters.sha(dest / base / 'model.pt'), paired_count=len(identities(task, data)[0]),
                   task=task, method=method, parking_head=adapters.sha(head_weights) if head_weights else None))
    print(task, method, summarize(task, data), flush=True)


def identities(task, data):
    if task == 'aebs':
        return data['initial'], data['appearance'], data['cells']
    if task == 'lane':
        return (data['states'][:, 0],)
    return data['states'][:, 0], data['kappas']


def precision(task, data):
    """Unsafe runs and runs that do not settle remain in the denominator."""
    if task == 'aebs':
        unsafe, stopped = data['outcomes'] == 'unsafe', data['outcomes'] == 'settled'
        raw = abs(data['terminal_states'][:, 0] - 5.5) * 100
        extra = dict()
    elif task == 'lane':
        states = data['states']
        unsafe = abs(states[:, :, 0]).max(axis=1) > 80
        stopped = np.ones(len(states), dtype=bool)
        raw = abs(states[:, 40:, 0]).max(axis=1)
        extra = dict(rmse_cm=float(np.sqrt(np.square(states[:, 1:, 0]).mean(axis=1)).mean()),
                     step_steer_deg=float((30 * abs(np.diff(data['actions'], axis=1))).mean()))
    else:
        states, kappas = data['states'], data['kappas']
        lat, gap = curve.margins(states, kappas[:, None])
        unsafe, stopped = ((lat <= 0) | (gap <= 0)).any(axis=1), states[:, -1, 3] == 0
        raw = abs(states[:, -1, 2] - 4) * 100
        extra = dict(mean_abs_lateral_cm=float(np.abs(states[:, :, 0]).mean() * 100),
                     min_lane_margin_m=float(lat.min()), min_obstacle_margin_m=float(gap.min()))
    return np.where(stopped & ~unsafe, raw, np.inf), unsafe, stopped, extra


def summarize(task, data):
    error, unsafe, stopped, extra = precision(task, data)
    tolerances = {}
    for percentile in (.5, .9, .95):
        value = np.quantile(error, percentile, method='inverted_cdf')
        tolerances[str(percentile)] = float(value) if np.isfinite(value) else None
    return dict(n=len(error), unsafe=int(unsafe.sum()), stopped_or_completed=int(stopped.sum()),
                counts={str(t): int((error <= t).sum()) for t in TOLERANCES_CM[task]},
                tolerance_cm=tolerances, **extra)


def verify_pairs(task, reference, arm):
    for expected, actual in zip(identities(task, reference), identities(task, arm)):
        if not np.array_equal(expected, actual):
            raise ValueError(f'{task}: arms differ in their paired starts, appearances or curvature')


def report(results, output, plot, allow_incomplete=False):
    data, effects, sources, pending = {}, {}, {}, {}
    for task in OVERLAY:
        files = {arm: results / ref for arm, ref in REFS.get(task, {}).items()}
        files.update({arm: output / task / arm / 'test.npz' for arm in OVERLAY[task]})
        missing = [arm for arm, path in files.items() if not path.exists()]
        if missing and (not allow_incomplete or 'own' in missing):
            raise FileNotFoundError(f'{task}: missing rollouts for {missing}')
        if missing:
            pending[task] = missing
            files = {arm: path for arm, path in files.items() if arm not in missing}
        runs = {}
        for name, path in files.items():
            with np.load(path) as archive:
                runs[name] = dict(archive)
        first = runs['own']
        for arm in runs.values():
            verify_pairs(task, first, arm)
        data[task] = {name: summarize(task, values) for name, values in runs.items()}
        sources[task] = {name: adapters.sha(path) for name, path in files.items()}
        rng = np.random.default_rng(202611300423)
        n = len(identities(task, first)[0])
        if task == 'aebs':
            strata = [np.flatnonzero((first['cells'] == cell).all(axis=1))
                      for cell in np.unique(first['cells'], axis=0)]
            ids = np.concatenate([rng.choice(group, (4000, len(group))) for group in strata], axis=1)
        else:
            ids = rng.integers(0, n, size=(4000, n))
        effects[task] = {}
        comparisons = {
            'aebs': ('spvc', 'spvt_parking', 'spvt', 'rgb_cnn'),
            'lane': ('spvc', 'spvt', 'spvt_safety', 'own_no_repair'),
            'curve': ('spvc', 'spvt', 'own_original'),
        }[task]
        all_scores = {name: precision(task, run)[0] for name, run in runs.items()}
        for comparator in comparisons:
            if comparator not in all_scores:
                continue
            effects[task][comparator] = {}
            for tolerance in TOLERANCES_CM[task]:
                diff = (all_scores['own'] <= tolerance).astype(float) - (all_scores[comparator] <= tolerance)
                sampled = diff[ids].mean(axis=1) * 100
                effects[task][comparator][str(tolerance)] = dict(
                    difference_pp=float(100 * diff.mean()),
                    paired_bootstrap_95_pp=np.quantile(sampled, [.025, .975]).tolist())
    adapters.write(output / 'summary.json', data)
    adapters.write(output / 'paired_effects.json', effects)
    adapters.write(output / 'result_hashes.json', sources)
    adapters.write(output / 'pending.json', pending)
    for task, systems in data.items():
        print(task, {name: system['counts'] for name, system in systems.items()})
    if plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), layout='constrained', sharey=True)
        names = {'aebs': 'AEBS: stopped at 5.5 m', 'lane': 'Lane: stayed in band, 2–8 s',
                 'curve': 'Curved road: stopped at 4 m'}
        labels = {'own': 'Ours', 'spvc': 'SPVC', 'spvt': 'SPVT'}
        for task, ax in zip(OVERLAY, axes):
            for method, colour in zip(labels, ('#166f71', '#b64e3b', '#556a9e')):
                name = 'spvt_parking' if (task, method) == ('aebs', 'spvt') else method
                if name not in data[task]:
                    continue
                row = data[task][name]
                label = labels[method]
                if name == 'spvt_parking':
                    label = 'SPVT adaptation + parking'
                elif method in adapters.ARMS[task]:
                    label += ' adaptation'
                elif task == 'aebs':
                    label += ' + parking'
                ax.plot(TOLERANCES_CM[task], [100 * k / row['n'] for k in row['counts'].values()],
                        color=colour, marker='o', label=label)
            ax.axhline(90, color='.65', linestyle='--', linewidth=.8)
            ax.set(title=names[task], xlabel='Tolerance (±cm)', ylim=(-4, 104))
            ax.set_xticks([3, 5, 8, 20, 50] if task == 'aebs' else TOLERANCES_CM[task])
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
        axes[0].set_ylabel('Safe and within tolerance (%)')
        fig.savefig(plot, dpi=200)
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='step', required=True)
    e = sub.add_parser('evaluate')
    e.add_argument('task', choices=OVERLAY)
    e.add_argument('method', choices=('spvc', 'spvt', 'spvt_parking'))
    e.add_argument('source', type=Path)
    e.add_argument('reference', type=Path)
    e.add_argument('destination', type=Path)
    e.add_argument('--upstream', type=Path, default=Path('../external/SPVT/model/model.py'))
    r = sub.add_parser('report')
    r.add_argument('results', type=Path)
    r.add_argument('destination', type=Path)
    r.add_argument('--plot', type=Path)
    r.add_argument('--allow-incomplete', action='store_true')
    a = parser.parse_args()
    torch.set_num_threads(4)
    if a.step == 'evaluate':
        eval_transfer(a.task, a.source, a.reference, a.destination, a.upstream, a.method)
    else:
        report(a.results, a.destination, a.plot, a.allow_incomplete)
