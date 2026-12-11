"""Run a fresh straight-road 200-step panel at the frozen rank-195 halfwidth."""
import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from . import lane_matched_evaluate as lane
from .lane_matched_data import write_json
from .lane_matched_native import sha
from .lane_neural_head_eval import NeuralHeadCamera
from .lane_tail_refinement import metrics


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('run', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('--seed', type=int, required=True)
    cli.add_argument('--count', type=int, default=256)
    cli.add_argument('--device', default='cuda')
    args = cli.parse_args()
    torch.set_num_threads(2)
    run, output = args.run, args.output
    data = lane.read(run/'contract.json')
    for checkpoint in ('head','actor'):
        if sha(run/f'{checkpoint}.pt')!=data[f'{checkpoint}_sha256']:
            raise ValueError('checkpoint differs from calibrated policy')
    with np.load(run/'calibration.npz') as cal:
        scores = cal['observation_score']
        assert len(scores)==199 and data['horizon']==200
        q = float(np.sort(scores)[194])
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/'protocol.json',dict(rank=195,calibration_n=199,q=q,seed=args.seed,
        horizon=200,count=args.count,head_sha256=data['head_sha256'],
        actor_sha256=data['actor_sha256'],calibration_sha256=sha(run/'calibration.npz')))
    camera = NeuralHeadCamera(run/'head.pt',run/'actor.pt',args.device)
    with ProcessPoolExecutor(10,mp_context=multiprocessing.get_context('spawn')) as pool:
        values = lane.collect(camera,lane.initial(args.seed,args.count),pool,10,48,'rank195_holdout',horizon=200)
    np.savez_compressed(output/'test.npz',**values)
    write_json(output/'summary.json',metrics(values,q))


if __name__=='__main__':
    main()
