"""Closed-loop evaluation of the pure-neural lane readout on the 12/07 paired protocol.

Same renderer, dynamics, seeds (dev 48 / calibration 199 / test 256), 200 steps and metrics as
lane_tail_refinement.py, so the SPVT and old-readout records from 12/07 pair trajectory by
trajectory. The controller only ever sees the head output y; the true state is used to log the
residual y - h(x) for CP and to score performance.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch

from Aebs.lane_keeping.policy import load_actor
from . import lane_matched_evaluate as lane
from .lane_matched_data import write_json
from .lane_matched_native import sha
from .lane_neural_head import ConvHead, FORMAT, load_backbone, tokens_of
from .lane_tail_refinement import CAL, DEV, TEST, metrics

ACTOR = Path('results/lane_matched_complete_20261125/own_certificate_repair_verified/package/actor.pt')


class SerialPool:
    """The sandbox forbids worker processes; rendering is ~3 ms/frame so run it in-process."""

    def map(self, fn, chunks):
        return map(fn, chunks)


class NeuralHeadCamera:
    def __init__(self, head_path, actor_path, device):
        self.device = device
        self.backbone, _ = load_backbone(device)
        payload = torch.load(head_path, map_location='cpu', weights_only=True)
        assert payload['format'] == FORMAT
        self.head = ConvHead()
        self.head.load_state_dict(payload['state_dict'])
        self.head.eval().to(device)
        self.actor = load_actor(actor_path).requires_grad_(False)

    @torch.inference_mode()
    def observation(self, pictures):
        out = []
        for i in range(0, len(pictures), 64):
            out.append(self.head(tokens_of(self.backbone, pictures[i:i + 64], self.device).float()).cpu())
        return torch.cat(out)

    def __call__(self, pictures, states):
        y = self.observation(pictures)
        nominal = torch.stack([states[:, 0] / 85, torch.deg2rad(states[:, 1]) / .30], 1)

        def call(z):
            return self.actor(torch.cat([z, torch.zeros_like(z[:, :1])], 1)).flatten()
        u = call(y)
        return u, (u - call(nominal)) * 30, y - nominal


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--head', type=Path, required=True)
    p.add_argument('--actor', type=Path, default=ACTOR)
    p.add_argument('--phases', nargs='+', default=['calibration', 'test'], choices=['dev', 'calibration', 'test'])
    p.add_argument('--device', default='cpu')
    a = p.parse_args()
    torch.set_num_threads(8)
    a.out.mkdir(parents=True, exist_ok=False)
    cam = NeuralHeadCamera(a.head, a.actor, a.device)
    source = {'head.pt': sha(a.head), 'actor.pt': sha(a.actor)}
    write_json(a.out / 'protocol.json', dict(
        horizon=200, dt=.05, source=source, script_sha256=sha(Path(__file__)),
        seeds=dict(dev=DEV, calibration=CAL, test=TEST), counts=dict(dev=48, calibration=199, test=256),
        camera='existing shared live straight-road renderer (in-process)',
        frontend='frozen DINOv2-S/14 16x16x384 patch tokens -> ConvHead, no hand-written geometry'))
    pool, q = SerialPool(), None
    plan = dict(dev=(DEV, 48), calibration=(CAL, 199), test=(TEST, 256))
    for phase in a.phases:
        seed, n = plan[phase]
        rows = lane.collect(cam, lane.initial(seed, n), pool, 1, 64, phase,
                            a.out if phase == 'test' else None, horizon=200)
        np.savez_compressed(a.out / f'{phase}.npz', **rows)
        if phase == 'calibration':
            s = np.sort(rows['observation_score'])
            q = float(s[math.ceil(.95 * (n + 1)) - 1])
            write_json(a.out / 'contract.json', dict(
                q=q, n=n, rank=math.ceil(.95 * (n + 1)), q_rank195=float(s[194]), horizon=200,
                source=source, calibration_sha256=sha(a.out / 'calibration.npz')))
        else:
            m = metrics(rows, q)
            if q is not None:
                m['in_tube_rank195'] = int((rows['observation_score'] <= float(np.sort(
                    np.load(a.out / 'calibration.npz')['observation_score'])[194])).sum())
                m['in_support_0.06'] = int((rows['observation_score'] <= .06).sum())
            write_json(a.out / f'{phase}_summary.json', m)
            print(phase, m, flush=True)


if __name__ == '__main__':
    main()
