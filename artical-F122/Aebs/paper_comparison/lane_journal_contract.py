"""Fit three CP sets on the same frozen lane controller and audit actual sets."""
import argparse
import math
from pathlib import Path
import time

import numpy as np
import torch

from .aebs_matched_data import write_json
from .lane_matched_native import sha

NAMES = ('uniform','diagonal','joint')


def score(panel, scale, action_scale):
    components = np.abs(panel['observation_residual']).max(axis=1)/scale
    if action_scale is not None:
        return np.maximum(components.max(axis=1),panel['action_score_deg']/action_scale)
    return components.max(axis=1)


def run(source, output, name, extra):
    from .spvt_task_own_barrier import configure
    configure(math.pi/6)
    from Aebs.lane_contract_comparison.audit import dynamic
    from Aebs.lane_keeping.learned_sbc import grid_boxes, unsafe_boxes, load_sbc_checkpoint
    from Aebs.lane_keeping.policy import load_actor
    from Aebs.lane_keeping.verify_learned import region_check
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    prior = source/'own_certificate_repair_v1'
    dev_path = prior/'evaluation_r3/own_calibration.npz'
    panel = source/'own_certificate_repair_verified/fresh_paired'
    cal_path, test_path = [panel/f'own_repaired_{part}.npz' for part in ('calibration','test')]
    dev,cal,test = [np.load(path) for path in (dev_path,cal_path,test_path)]
    scale = np.ones(2) if name=='uniform' else np.quantile(np.abs(dev['observation_residual']).max(1),.95,axis=0)
    action_scale = float(np.quantile(dev['action_score_deg'],.95)) if name=='joint' else None
    values = np.sort(score(cal,scale,action_scale))
    rank=int(np.ceil(.95*(len(values)+1)))
    q=float(values[rank-1])
    contract=dict(width=(q*scale).tolist(),action=None if action_scale is None else q*action_scale/30)
    actor_path=prior/'actor_r3/actor.pt'
    barrier_path=prior/'barrier_r8_q20/sbc.pt'
    actor=load_actor(actor_path).double().requires_grad_(False)
    barrier=load_sbc_checkpoint(barrier_path)[0].double().requires_grad_(False)
    initial,_=region_check(barrier,*grid_boxes([-.6/.85,-math.radians(7)/.30],
                           [.6/.85,math.radians(7)/.30],16),True,'affine')
    unsafe,_=region_check(barrier,*unsafe_boxes(16),False,'affine')
    assert initial['passed'] and unsafe['passed']
    config=dict(grid=40,max_depth=21,max_pending=500000,error_subdivisions=8,invariant_level=1.)
    start=time.monotonic()
    result=dynamic(actor,barrier,0.,contract,extra/(math.pi/6),config)
    write_json(output,dict(arm=name,extra_steering_rad=extra,contract=contract,score_rank=rank,
        n_cal=len(values),n_test=len(test['observation_residual']),covered=int((score(test,scale,action_scale)<=q).sum()),
        initial=initial,unsafe=unsafe,audit=result,seconds=time.monotonic()-start,config=config,
        bindings={str(path):sha(path) for path in (actor_path,barrier_path,dev_path,cal_path,test_path)},
        scope='numerical sublevel check for allowed visual residuals and additive bounded steering perturbation; CP trajectories evaluated without actuator perturbation'))
    print(name,extra,result['status'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('arm',choices=NAMES)
    p.add_argument('extra',type=float)
    a=p.parse_args()
    if not math.isfinite(a.extra) or a.extra<0:
        p.error('finite nonnegative additive steering required')
    torch.set_num_threads(2)
    run(a.source,a.output,a.arm,a.extra)
