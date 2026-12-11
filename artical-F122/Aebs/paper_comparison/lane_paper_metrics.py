"""SPVT reward and verification-horizon comparison on one frozen straight-road protocol."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np
import torch

from . import lane_matched_evaluate as lane
from .lane_matched_data import write_json
from .lane_matched_native import sha


SOURCE = Path('results/lane_matched_complete_20261125')
REPAIR = SOURCE / 'own_certificate_repair_v1'
OWN = REPAIR / 'repaired_r3'
BASELINE = Path('results/journal_lane_20261129')
HORIZONS = (5, 10, 20, 40, 80, 160, 200)
STEPS = 200
TEST_SEED, CAL_SEED, AUDIT_SEED = 202611300501, 202611300502, 202611300503
TEST_N, CAL_N, AUDIT_N = 100, 199, 2000


def read(path):
    return json.loads(path.read_text())


def load_native(arm):
    source = SOURCE if arm == 'bound_gap' else BASELINE
    root = (source / 'native').resolve()
    sys.path[:0] = [str(root), str(root / 'spvt')]
    from model.model import get_model
    selection = read(source / 'evaluation_native/native_selection.json')['selected']
    checkpoint = Path(selection['path'])
    if sha(checkpoint) != selection['sha256']:
        raise ValueError('SPVT selected checkpoint changed')
    model = get_model()
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=False)['model_state_dict'])
    return model.eval().requires_grad_(False), selection


def rollout(out, arm, device):
    out.mkdir(parents=True, exist_ok=False)
    if arm == 'ours':
        camera = lane.OwnCamera(OWN, device)
        source = {name: sha(OWN / name) for name in ('actor.pt', 'patch_projection.pt')}
    else:
        model, selection = load_native(arm)
        camera = lane.NativeCamera(model)
        source = dict(native_checkpoint=selection['sha256'])
    write_json(out / 'protocol.json', dict(arm=arm, horizon=STEPS, dt=.05, camera='shared live straight-road renderer',
               test=dict(seed=TEST_SEED, n=TEST_N), calibration=dict(seed=CAL_SEED, n=CAL_N),
               source=source, device=device, evaluation_sha256=sha(Path(lane.__file__))))
    with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context('spawn')) as pool:
        if arm == 'ours':
            cal = lane.collect(camera, lane.initial(CAL_SEED, CAL_N), pool, 8, 64, 'calibration', horizon=STEPS)
            np.savez_compressed(out / 'calibration.npz', **cal)
            scores = cal['observation_score']
            rank = math.ceil(.95 * (len(scores) + 1))
            write_json(out / 'contract.json', dict(radius=float(np.sort(scores)[rank - 1]),
                       n=len(scores), rank=rank, horizon=STEPS, sha256=sha(out / 'calibration.npz')))
        test = lane.collect(camera, lane.initial(TEST_SEED, TEST_N), pool, 8, 64, 'test', out, horizon=STEPS)
    np.savez_compressed(out / 'test.npz', **test)


def certification_rows(prefix):
    # Theorem 2 uses log(2/delta). A separate column corrects across displayed K.
    def low(k, delta):
        return max(0., k / len(prefix) - math.sqrt(math.log(2 / delta) / (2 * len(prefix))))
    return [dict(horizon=k, certified=int(np.count_nonzero(prefix >= k)), n=len(prefix),
                 lower=low(np.count_nonzero(prefix >= k), .05),
                 simultaneous_lower=low(np.count_nonzero(prefix >= k), .05 / len(HORIZONS)))
            for k in HORIZONS]


@torch.inference_mode()
def prefix_audit(out, arm, method, radius, splits, lateral_limit_cm, heading_limit_deg=90.):
    out.mkdir(parents=True, exist_ok=False)
    initial = lane.initial(AUDIT_SEED, AUDIT_N)
    started = time.monotonic()
    if arm == 'ours':
        from Aebs.lane_keeping.policy import load_actor
        from Aebs.lane_keeping.learned_sbc import error_boxes, transitions
        from .spvt_task_own_barrier import configure
        configure(math.pi / 6)
        actor = load_actor(OWN / 'actor.pt').double().requires_grad_(False)
        dtype = torch.float64
        errors = error_boxes(radius, splits)
        limit = torch.tensor([.8 / .85, 1.], dtype=dtype) - 1e-9
        scale = torch.tensor([85., math.degrees(.30)], dtype=torch.float64)

        def step(lo, hi):
            ends = [transitions(actor, lo, hi, 0., el, eh, 'affine') for el, eh in errors]
            lows, highs = (torch.stack(column) for column in zip(*ends))
            return lows.amin(0), highs.amax(0)

        def safe(lo, hi):
            return ((lo >= -limit) & (hi <= limit)).all(dim=1)
        model_hash = sha(OWN / 'actor.pt')
    else:
        from .precision_adapters import interval
        model, selection = load_native(arm)
        dtype = torch.float32 if method == 'crown' else torch.float64
        model = model.to(dtype=dtype)
        model_hash = selection['sha256']
        scale = torch.ones(2, dtype=dtype)
        if method == 'crown':
            from auto_LiRPA import BoundedModule, BoundedTensor
            from auto_LiRPA.perturbations import PerturbationLpNorm
            network = BoundedModule(model, (torch.zeros(2, 10, dtype=dtype),
                                           torch.zeros(2, 2, dtype=dtype)), device='cpu')
            network.eval()

        def step(lo, hi):
            z = lo.new_full((len(lo), 10), .8)
            if method == 'crown':
                s = BoundedTensor((lo+hi)/2, PerturbationLpNorm(norm=np.inf, x_L=lo, x_U=hi))
                l = BoundedTensor(torch.zeros_like(z), PerturbationLpNorm(norm=np.inf, x_L=-z, x_U=z))
                al, ah = network.compute_bounds(x=(l, s), method='CROWN')
            else:
                lower, upper = interval(model.generator.model, torch.cat((-z, lo), 1), torch.cat((z, hi), 1))
                al, ah = interval(model.controller.network, lower, upper)
            al, ah = al.flatten().clamp(-1, 1), ah.flatten().clamp(-1, 1)
            if torch.equal(lo, hi):
                action_width_deg.extend(((ah - al) * 30).tolist())

            def propagate(x, a):
                return torch.stack([x[:, 0] + 25 * torch.deg2rad(x[:, 1]).sin(),
                                    x[:, 1] + torch.rad2deg(.1 * (a * (math.pi / 6)).tan())], 1)
            padding = 2e-5 if method == 'crown' else 1e-10
            return propagate(lo, al) - padding, propagate(hi, ah) + padding

        def safe(lo, hi):
            return ((lo[:, 0] >= -lateral_limit_cm) & (hi[:, 0] <= lateral_limit_cm)
                    & (lo[:, 1] >= -heading_limit_deg) & (hi[:, 1] <= heading_limit_deg))

    action_width_deg = []
    prefix = np.zeros(AUDIT_N, dtype=int)
    for first in range(0, len(initial), 64):
        x = torch.from_numpy(initial[first:first+64]).to(dtype=dtype) / scale
        ids = torch.arange(first, first + len(x))
        lo, hi = x.clone(), x.clone()
        for k in range(1, STEPS + 1):
            lo, hi = step(lo, hi)
            passed = safe(lo, hi)
            ids, lo, hi = ids[passed], lo[passed], hi[passed]
            if not len(ids):
                break
            prefix[ids.numpy()] = k
    np.savez_compressed(out / 'prefix.npz', initial=initial, prefix=prefix)
    report = dict(arm=arm, method=method, radius=radius, error_splits=splits if arm == 'ours' else None,
                  lateral_limit_cm=80 if arm == 'ours' else lateral_limit_cm, steps=certification_rows(prefix),
                  elapsed_s=time.monotonic()-started, model_sha256=model_hash,
                  scope='numerical reachable enclosure; conditional on stated perturbation set; no outward rounding')
    if arm != 'ours':
        from scipy.stats import beta
        report['heading_guard_deg'] = heading_limit_deg
        report['initial_action_width_deg'] = dict(mean=float(np.mean(action_width_deg)),
                                                   p95=float(np.quantile(action_width_deg,.95)))
        for row in report['steps']:
            k, n = row['certified'], row['n']
            row['clopper_pearson_lower_95'] = float(beta.ppf(.05,k,n-k+1)) if k else 0.
            row['clopper_pearson_simultaneous_lower_95'] = (
                float(beta.ppf(.05/len(HORIZONS),k,n-k+1)) if k else 0.)
    write_json(out / 'summary.json', report)
    print(report, flush=True)


def invariant(out, radius, level):
    from .spvt_task_own_barrier import configure
    configure(math.pi / 6)
    from Aebs.lane_keeping import verify_learned
    verify_learned.main(['--actor', str(OWN / 'actor.pt'), '--sbc', str(REPAIR / 'barrier_r8_q20/sbc.pt'),
                         '--output-dir', str(out), '--radius', str(radius), '--grid', '40',
                         '--depth', '21', '--error-splits', '8', '--invariant-level', str(level), '--stop-on-witness'])


@torch.inference_mode()
def cell_invariant(out, radius, grid, splits, domain_fraction=1.):
    """Certify a union of cells by pruning every cell that can leave the union."""
    from Aebs.lane_keeping.policy import load_actor
    from Aebs.lane_keeping.learned_sbc import error_boxes, grid_boxes, transitions
    from .spvt_task_own_barrier import configure

    configure(math.pi / 6)
    started = time.monotonic()
    actor = load_actor(OWN / 'actor.pt').double().requires_grad_(False)
    # Use a closed rectangle strictly inside the previously declared unsafe sets.
    limit = (np.array([.8 / .85, 1.]) - 1e-9) * domain_fraction
    initial = np.array([.6 / .85, math.radians(7) / .30])
    if np.any(initial >= limit):
        raise ValueError("audit domain must strictly contain the initial box")
    lower, upper = grid_boxes(-limit, limit, grid)
    width = 2 * limit / grid
    error = error_boxes(radius, splits)
    starts = ((lower.numpy() <= initial) & (upper.numpy() >= -initial)).all(axis=1)
    targets = []
    for el, eh in error:
        ends = [transitions(actor, lo, hi, 0., el, eh, 'affine')
                for lo, hi in zip(lower.split(8192), upper.split(8192))]
        lo, hi = (torch.cat(column).numpy() for column in zip(*ends))
        # Every grid cell intersecting the interval is considered a possible successor.
        lo = np.floor((lo + limit) / width - 1e-8).astype(np.int32)
        hi = np.floor((hi + limit) / width + 1e-8).astype(np.int32)
        outside = ((lo < 0) | (hi >= grid)).any(axis=1)
        lo, hi = np.clip(lo, 0, grid - 1), np.clip(hi, 0, grid - 1)
        targets.append((lo[:, 0], lo[:, 1], hi[:, 0]+1, hi[:, 1]+1, outside))

    kept = np.ones(grid**2, dtype=bool)
    history = []
    while True:
        prefix = np.pad((~kept).reshape(grid, grid).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        successor_ok = kept.copy()
        for i0, j0, i1, j1, outside in targets:
            intersects_removed = prefix[i1,j1] + prefix[i0,j0] != prefix[i0,j1] + prefix[i1,j0]
            successor_ok &= ~outside & ~intersects_removed
        removed = int(kept.sum() - successor_ok.sum())
        kept = successor_ok
        history.append(removed)
        if not removed:
            break
    missing = int((starts & ~kept).sum())
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / 'cell_set.npz', certified=kept.reshape(grid, grid), limit=limit,
                        required=starts.reshape(grid, grid))
    report = dict(passed=missing == 0, grid=grid, error_splits=splits, radius=radius,
                  kept=int(kept.sum()), required=int(starts.sum()), initial_cells_missing=missing,
                  removed_per_iteration=history, elapsed_s=time.monotonic()-started,
                  actor_sha256=sha(OWN / 'actor.pt'),
                  scope='Continuous cells and conditional box invariance, numerical float64 with padding, no directed rounding')
    write_json(out / 'certificate.json', report)
    print(report, flush=True)


def nominal_summary(out):
    rows, rewards = {}, {}
    for arm in ('ours', 'bound_gap', 'safety_loss'):
        filename = out / arm / 'test.npz'
        with np.load(filename) as d:
            states = d['states']
            if arm == 'ours':
                initial = states[:, 0].copy()
            elif not np.array_equal(initial, states[:, 0]):
                raise ValueError('paired initial states differ')
            lateral = abs(states[:, 1:, 0].astype(np.float64))
            rewards[arm] = (1 - np.minimum(1., lateral / 100)).sum(axis=1)
            rows[arm] = dict(n=len(lateral), reward_200=float(rewards[arm].mean()),
                             safe_80cm=int(np.count_nonzero(lateral.max(axis=1) <= 80)),
                             strict_6cm=int(np.count_nonzero(lateral[:, 39:].max(axis=1) <= 6)),
                             rmse_cm=float(np.sqrt((lateral**2).mean(axis=1)).mean()),
                             action_change_deg=float(30 * abs(np.diff(d['actions'], axis=1)).mean()),
                             test_sha256=sha(filename))
            if arm == 'ours':
                q = read(out / arm / 'contract.json')['radius']
                rows[arm]['tube_coverage_count'] = int((d['observation_score'] <= q).sum())
    ids = np.random.default_rng(202611300504).integers(0, TEST_N, size=(4000, TEST_N))
    for arm in ('bound_gap', 'safety_loss'):
        diff = rewards['ours'] - rewards[arm]
        rows[arm]['reward_gain_of_ours'] = float(diff.mean())
        rows[arm]['paired_bootstrap_interval'] = np.quantile(diff[ids].mean(axis=1), [.025, .975]).tolist()
    write_json(out / 'nominal_summary.json', rows)
    print(rows, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['rollout', 'prefix', 'invariant', 'cells', 'summary'])
    p.add_argument('output', type=Path)
    p.add_argument('--arm', choices=['ours', 'bound_gap', 'safety_loss'], default='ours')
    p.add_argument('--device', default='cuda')
    p.add_argument('--radius', type=float)
    p.add_argument('--lateral-limit-cm', type=float, default=80.)
    p.add_argument('--heading-limit-deg',type=float,default=90.)
    p.add_argument('--grid', type=int, default=256)
    p.add_argument('--splits', type=int)
    p.add_argument('--level', type=float, default=1.)
    p.add_argument('--method', choices=['ibp', 'crown', 'affine'], default='ibp')
    a = p.parse_args()
    torch.set_num_threads(3)
    if a.mode == 'rollout':
        rollout(a.output, a.arm, a.device)
    elif a.mode == 'prefix':
        if a.splits is not None and a.splits < 1:
            p.error('--splits must be positive')
        if a.arm == 'ours' and a.radius is None:
            p.error('our common-box prefix audit requires --radius')
        prefix_audit(a.output, a.arm, a.method, a.radius,
                     1 if a.splits is None else a.splits, a.lateral_limit_cm, a.heading_limit_deg)
    elif a.mode == 'invariant':
        invariant(a.output, a.radius, a.level)
    elif a.mode == 'cells':
        splits = 4 if a.splits is None else a.splits
        if a.radius is None or not math.isfinite(a.radius) or a.radius < 0 or min(a.grid, splits) < 1:
            p.error('cell audit requires --radius and positive grid and splits')
        cell_invariant(a.output, a.radius, a.grid, splits)
    else:
        nominal_summary(a.output)


if __name__ == '__main__':
    main()
