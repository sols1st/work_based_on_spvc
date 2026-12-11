"""Fit or audit the straight-road NonnegativeSBC under a preset CP tolerance rank."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from .lane_matched_native import sha
from .spvt_task_own_barrier import configure


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('train','audit'))
    cli.add_argument('run', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('--barrier', type=Path)
    cli.add_argument('--feedback', type=Path)
    cli.add_argument('--epochs', type=int, default=5500)
    cli.add_argument('--learning-rate', type=float, default=.00035)
    cli.add_argument('--drift-weight', type=float, default=15.)
    cli.add_argument('--seed', type=int, default=25)
    cli.add_argument('--grid', type=int, default=64)
    args = cli.parse_args()
    args_run = args.run
    actor = args_run/'actor.pt'
    contract = json.loads((args_run/'contract.json').read_text())
    if sha(actor)!=contract['actor_sha256'] or sha(args_run/'head.pt')!=contract['head_sha256']:
        raise ValueError('deployed package differs from calibration')
    scores = np.load(args_run/'calibration.npz')['observation_score']
    if len(scores)!=199 or contract['horizon']!=200:
        raise ValueError('expected 199 calibration trajectories of 200 steps')
    radius = float(np.sort(scores)[194])
    train = configure(math.pi/6)
    common = ['--actor',str(actor),'--output-dir',str(args.output),'--radius',str(radius)]
    if args.stage=='train':
        common += ['--sublevel-one','--epochs',str(args.epochs),'--learning-rate',str(args.learning_rate),
                   '--drift-weight',str(args.drift_weight),'--seed',str(args.seed)]
        if args.barrier:
            common += ['--resume',str(args.barrier)]
        if args.feedback:
            common += ['--extra-states',str(args.feedback)]
        train.main(common)
    else:
        if args.barrier is None:
            cli.error('audit needs a barrier')
        from Aebs.lane_keeping.verify_learned import main as audit
        audit(common+['--sbc',str(args.barrier),'--grid',str(args.grid),'--depth','22',
                      '--error-splits','8','--invariant-level','1','--stop-on-witness'])


if __name__=='__main__':
    main()
