"""Single-seed pilot for native SPVT safety loss and lane smoothness variants."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import math
import multiprocessing
from pathlib import Path
import shutil

import torch

from Aebs.lane_keeping.learned_sbc import save_actor
from Aebs.lane_keeping.policy import load_actor
from . import lane_matched_evaluate as lane
from .lane_matched_own import rollout_cost
from .lane_matched_native import sha

REPAIR = 'own_certificate_repair_v1/repaired_r3'
WEIGHTS = (.25, .75)


def smooth_fit(source, output):
    source = source/REPAIR
    rng = torch.Generator().manual_seed(2026112958)
    scale = torch.tensor([.6/.85, math.radians(7)/.30])
    start = load_actor(source/'actor.pt').requires_grad_(False)
    for weight in WEIGHTS:
        output_arm = output / f'smooth_{round(weight*100):02d}'
        output_arm.mkdir(exist_ok=False)
        shutil.copy2(source/'patch_projection.pt', output_arm/'patch_projection.pt')
        model = load_actor(source/'actor.pt').requires_grad_(True)
        opt = torch.optim.Adam(model.parameters(), lr=5e-5)
        for _ in range(400):
            x = (2*torch.rand(96,2,generator=rng)-1)*scale
            step_error = .4*torch.rand(96,32,2,generator=rng)-.2
            bias = .4*torch.rand(96,1,2,generator=rng)-.2
            step_error[::3] = 0
            step_error[1::3] = bias[1::3]
            fit = rollout_cost(model,x,step_error,smooth_weight=weight).mean()
            obs = torch.cat([x,torch.zeros_like(x[:,:1])],1)
            imitate = 2*(model(obs)-start(obs)).square().mean()
            opt.zero_grad()
            (fit+imitate).backward()
            opt.step()
        save_actor(output_arm/'actor.pt', model)
        lane.write_json(output_arm/'training.json',dict(smoothness_weight=weight, design_radius=.20,
            steps=400, horizon=32, seed=2026112958, original_actor=sha(source/'actor.pt'),
            actor=sha(output_arm/'actor.pt'), projection=sha(output_arm/'patch_projection.pt')))
        print('trained',output_arm,flush=True)


def evaluate(source, output, phase, device):
    lane.CAL_SEED, lane.TEST_SEED = 2026112701, 2026112702
    is_native = phase in ('native', 'native-pilot')
    folder = output/('evaluation_native' if phase=='native' else
                     'pilot_native' if is_native else 'evaluation_smooth')
    folder.mkdir(exist_ok=False)
    with ProcessPoolExecutor(10,mp_context=multiprocessing.get_context('spawn')) as pool:
        if is_native:
            epochs = (20,) if phase=='native-pilot' else (20,40,60,80,100)
            camera, _ = lane.select_native(output,folder,pool,10,96,epochs)
            lane.run_arm('spvt',camera,folder,pool,10,128)
        else:
            for weight in WEIGHTS:
                name=f'smooth_{round(weight*100):02d}'
                camera=lane.OwnCamera(output/name,device)
                lane.run_arm(name,camera,folder,pool,10,96)
                del camera
    lane.write_json(folder/'protocol.json', dict(device='cpu' if is_native else device,
        phase=phase, calibration_seed=lane.CAL_SEED,test_seed=lane.TEST_SEED,counts=lane.COUNTS,
        scenario='same 160-step single-renderer straight lane protocol as 11/26 fresh paired comparison'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['fit','native','native-pilot','own'])
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    torch.set_num_threads(3)
    if args.phase=='fit':
        smooth_fit(args.source,args.output)
    else:
        evaluate(args.source,args.output,args.phase,args.device)
