"""Paired 5D stress test with earlier braking, larger pose errors and steering ablations."""
import argparse
from pathlib import Path

import numpy as np
import torch

from Aebs.curve_braking import plant
from Aebs.curve_braking.diagnostics import StraightSteering, summarize
from Aebs.curve_braking.evaluate import collect, digest, save
from Aebs.curve_braking.models import Actor, Proxy
from Aebs.curve_braking.vision import Encoder


class Approach(torch.nn.Module):
    def __init__(self, actor, fixed_brake=False):
        super().__init__()
        self.actor = actor
        self.fixed_brake = fixed_brake

    def forward(self, observation, *state):
        action = self.actor(observation, *state)
        brake = torch.full_like(action[:,0],-2.) if self.fixed_brake else action[:,0]
        action[:,0] = torch.where(4.+2.*observation[:,2] > 5.9, 0., brake)
        return action


def main(source, output, device, staged):
    output.mkdir(exist_ok=False)
    # Module-local experimental protocol; earlier releases retain their own domain.
    plant.INIT_LO = np.array([-.45,-.10,6.10,2.10,-.035])
    plant.INIT_HI = np.array([ .45, .10,7.30,2.40, .035])
    plant.KAPPAS = np.array([-.026,-.02,.02,.026])
    plant.HORIZON = 24
    seed, n = (2026112992 if staged else 2026112991), 100
    weights = '../external/dinov2_weights/dinov2_vits14_pretrain.pth'
    save(output/'protocol.json',dict(initial_low=plant.INIT_LO.tolist(), initial_high=plant.INIT_HI.tolist(),
         curvatures=plant.KAPPAS.tolist(),seed=seed,n=n,horizon=plant.HORIZON,
         staged_braking=staged,
         scope='descriptive stress test only; source proof applies to its original domain',
         files={name:digest(source/name) for name in ('pca.pt','actor.pt','neural.pt')},
         backbone_sha256=digest(weights),device=device))
    load = lambda name: torch.load(source/name,map_location='cpu',weights_only=True)
    pca = load('pca.pt')
    proxy = Proxy('neural',pca['basis'].shape[1]).eval()
    proxy.load_state_dict(load('neural.pt'))
    actor = Actor().eval()
    actor.load_state_dict(load('actor.pt'))
    encoder = Encoder('../external/dinov2',weights,device)
    rows = {}
    if staged:
        full = Approach(actor)
        systems = [('both',full),('brake_only',StraightSteering(full)),
                   ('steering_fixed_brake',Approach(actor,fixed_brake=True))]
    else:
        class FixedBrake(torch.nn.Module):
            def forward(self,*args):
                action = actor(*args)
                action[:,0] = -2.
                return action
        systems = [('both',actor),('brake_only',StraightSteering(actor)),('steering_fixed_brake',FixedBrake())]
    for name, policy in systems:
        data = collect(n,seed,encoder,pca,proxy,policy)
        initial = data['states'][:,0]
        if rows:
            assert np.array_equal(initial, first)
        else:
            first = initial.copy()
        np.savez_compressed(output/f'{name}.npz',**data)
        rows[name] = summarize(data['states'],data['kappas'])
        print(name,rows[name],flush=True)
    save(output/'summary.json',rows)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--device',default='cuda')
    p.add_argument('--staged',action='store_true')
    a=p.parse_args()
    torch.set_num_threads(3)
    main(a.source,a.output,a.device,a.staged)
