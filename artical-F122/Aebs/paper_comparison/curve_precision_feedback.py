"""Precision braking with the original curve certificate's action bounds."""
import argparse
from pathlib import Path

import numpy as np
import torch

from Aebs.curve_braking import plant
from Aebs.curve_braking.evaluate import collect, digest, save, verify_checkpoint
from Aebs.curve_braking.models import Actor, Proxy
from Aebs.curve_braking.vision import Encoder


class DiscreteStoppingPolicy(torch.nn.Module):
    """Use the same sampled-speed update as the test plant to target 4 m."""
    def __init__(self, steering_actor):
        super().__init__()
        self.steering_actor = steering_actor

    def forward(self, obs, speed, steering, kappa):
        e, heading, distance = obs[:, 0] * .65, obs[:, 1] * .19, 4 + obs[:, 2] * 2
        station_gain = heading.cos() / (1 - kappa * e).clamp_min(.90)
        desired = (distance - 4).clamp_min(0)
        lower = torch.full_like(speed, 1.20)
        upper = torch.full_like(speed, 3.50)
        ticks = torch.arange(1, plant.HORIZON + 1, dtype=speed.dtype, device=speed.device)

        for _ in range(16):
            brake = (lower + upper) * .5
            next_speeds = (speed[:, None] - plant.DT * brake[:, None] * ticks).clamp_min(0)
            travel = next_speeds.sum(dim=1) * plant.DT * station_gain
            lower = torch.where(travel > desired, brake, lower)
            upper = torch.where(travel <= desired, brake, upper)
        brake = ((lower + upper) * .5).clamp(1.20, 3.50)
        turn = self.steering_actor(obs, speed, steering, kappa)[:, 1].clamp(-.16, .16)
        # The original sufficient conditions use only brake >= 1.20 and
        # |turn| <= .16 over the barrier's sublevel set.
        return torch.stack((-brake, turn), dim=1)


def run(source, output, device):
    weights = '../external/dinov2_weights/dinov2_vits14_pretrain.pth'
    encoder = Encoder('../external/dinov2', weights, device)
    load = lambda file: torch.load(source / file, map_location='cpu', weights_only=True)
    pca = load('pca.pt')
    model = Proxy('neural', pca['basis'].shape[1]).eval()
    model.load_state_dict(load('neural.pt'))
    original = Actor().eval()
    original.load_state_dict(load('actor.pt'))
    systems = {'own_original': original, 'own': DiscreteStoppingPolicy(original).eval()}
    for kind, actor in systems.items():
        folder = output / kind
        folder.mkdir(parents=True, exist_ok=False)
        save(folder / 'protocol.json', dict(
            policy=kind, calibration_seed=202611300451, test_seed=202611300452,
            calibration_count=199, test_count=200,
            initial_lo=plant.INIT_LO.tolist(), initial_hi=plant.INIT_HI.tolist(),
            stopping_target_m=4.0, horizons=plant.HORIZON, curvatures=plant.KAPPAS.tolist(),
            checkpoints={name: digest(source / name) for name in ('actor.pt', 'neural.pt', 'pca.pt', 'barrier.pt')},
            script=digest(__file__), backbone=digest(weights), device=device,
            brake_floor=1.2, steer_rate_limit=.16))
        cal = collect(199, 202611300451, encoder, pca, model, actor)
        np.savez_compressed(folder / 'calibration.npz', **cal)
        q = float(np.sort(cal['scores'])[189])
        cert = verify_checkpoint(source / 'barrier.pt', q)
        cert['calibration_sha256'] = digest(folder / 'calibration.npz')
        cert['policy_contract'] = (
            'global explicit action clamps, acceleration <= -1.20 and abs(turn_rate) <= 0.16'
            if kind == 'own' else 'original certified actor structure')
        save(folder / 'certificate.json', cert)
        test = collect(200, 202611300452, encoder, pca, model, actor)
        np.savez_compressed(folder / 'test.npz', **test)
        print(kind, q, cert['passed'], int(test['success'].sum()), int(test['unsafe'].sum()),
              np.quantile(abs(test['states'][:, -1, 2] - 4), [.5, .9, .95]).tolist(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--threads', type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run(args.source, args.output, args.device)
