"""Matched geometry stress panel using frozen straight-road checkpoints."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import multiprocessing
from pathlib import Path
import sys

import numpy as np
import torch

from .lane_matched_evaluate import OwnCamera, NativeCamera, initial, plant, summarize, metrics
from .lane_matched_data import write_json
from .lane_matched_native import sha
from .static_road_camera import StaticRoadCamera

CAMERAS = {}


def render(states, curvature):
    if curvature not in CAMERAS:
        CAMERAS[curvature] = StaticRoadCamera(curvature)
    camera = CAMERAS[curvature]
    return np.stack([camera.frame([e/100,np.deg2rad(theta)]) for e,theta in states])


@torch.inference_mode()
def scenario(camera, x0, curvature, pool):
    x = torch.from_numpy(x0.copy())
    trajectory, actions = [x.numpy().copy()], []
    for _ in range(160):
        chunks = np.array_split(x.numpy(),8)
        images = np.concatenate(list(pool.map(partial(render,curvature=curvature),chunks)))
        u, _, _ = camera(images,x)
        following = plant(x,u)
        heading = torch.deg2rad(x[:,1])
        curvature_advance = .25*torch.cos(heading)/(1-curvature*x[:,0]/100)
        following[:,1] -= torch.rad2deg(curvature*curvature_advance)
        x = following
        trajectory.append(x.numpy().copy())
        actions.append(u.numpy())
    states = np.stack(trajectory,axis=1)
    controls = np.stack(actions,axis=1)
    return dict(states=states,actions=controls,**metrics(states,controls))


def run(prior, output, device, count):
    output.mkdir(exist_ok=False)
    base = prior/'native'
    sys.path[:0] = [str(base.resolve()),str((base/'spvt').resolve())]
    from model.model import get_model
    native = get_model()
    checkpoint = base/'spvt/logs/matched/ckpts/checkpoint_epoch_80.pth'
    native.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['model_state_dict'])
    own = prior/'own'
    actor = prior/'own_certificate_repair_verified/package/actor.pt'
    if not actor.exists():
        actor = prior/'own_certificate_repair_v1/repaired_r3/actor.pt'
    cameras = [('spvt_bound_gap',NativeCamera(native)),('ours_repaired',OwnCamera(own,device,actor))]
    curves = [-.02,-.01,0.,.01,.02]
    write_json(output/'protocol.json',dict(curvatures=curves,seeds=list(range(2026112930,2026112935)),
        initial_n=count,horizon=160,same_curved_rgb_renderer=True,both_policies_use_camera_only=True,
        scope='descriptive transfer from frozen straight-lane weights, no certificate transfer or curved training',
        actor=sha(actor),projection=sha(own/'patch_projection.pt'),spvt_checkpoint=sha(checkpoint),device=device))
    rows = {}
    with ProcessPoolExecutor(8,mp_context=multiprocessing.get_context('spawn')) as pool:
        for name,camera in cameras:
            rows[name] = {}
            for index,kappa in enumerate(curves):
                samples = initial(2026112930+index,count)
                record = scenario(camera,samples,kappa,pool)
                np.savez_compressed(output/f'{name}_{index}.npz',**record)
                rows[name][str(kappa)] = summarize(record,{})
                print(name,kappa,rows[name][str(kappa)],flush=True)
            write_json(output/'summary.json',rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prior',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--count',type=int,default=48)
    a=parser.parse_args()
    torch.set_num_threads(2)
    if a.count < 1:
        parser.error('--count must be positive')
    run(a.prior,a.output,a.device,a.count)
