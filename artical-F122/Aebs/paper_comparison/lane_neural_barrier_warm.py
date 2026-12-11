"""Initialize a NonnegativeSBC from certified straight-road development cells."""
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

from Aebs.lane_keeping.learned_sbc import NonnegativeSBC, raw, save_barrier, sha256


def fit(cells, actor, output):
    torch.set_num_threads(4)
    torch.manual_seed(1204)
    data = np.load(cells)
    keep, limit = data['certified'], data['limit']
    steps = 2 * limit / keep.shape
    distance = distance_transform_edt(~keep, sampling=steps) - distance_transform_edt(keep, sampling=steps)
    coords = [np.linspace(-m+d/2, m-d/2, n) for m,d,n in zip(limit,steps,keep.shape)]
    x = torch.tensor(np.stack(np.meshgrid(*coords, indexing='ij'),-1).reshape(-1,2),dtype=torch.float32)
    signed = torch.from_numpy(distance.flatten()).float()
    inside = torch.from_numpy(data['required'].flatten())
    barrier = NonnegativeSBC([2,48,32,1],nonnegative_activation='relu')
    opt = torch.optim.Adam(barrier.parameters(),lr=.004)
    target = (signed*1000 - 3.).clamp(-20.,35.)
    with torch.no_grad():
        barrier.layers[-1].weight.mul_(20)
        barrier.layers[-1].bias.mul_(20)
    bd = (signed.abs()<.09).nonzero().flatten()
    x_region = torch.rand(32768,2)*2.6-1.3
    edges = torch.linspace(-1.3,1.3,1500)
    boundary = torch.cat([torch.stack((edges,torch.full_like(edges,y)),1) for y in (-1.,1.)]+
                         [torch.stack((torch.full_like(edges,y),edges),1) for y in (-.8/.85,.8/.85)])
    x_region = torch.cat((x_region,boundary))
    unsafe = (x_region[:,0].abs()>=.8/.85)|(x_region[:,1].abs()>=1)
    ui, ii = x_region[unsafe], x[inside]
    for step in range(10000):
        ids = torch.cat([torch.randint(len(x),(768,)),bd[torch.randint(len(bd),(768,))]])
        loss = ((raw(barrier,x[ids])-target[ids])/20).square().mean()
        b0 = raw(barrier,ii[torch.randint(len(ii),(256,))])/20
        bu = raw(barrier,ui[torch.randint(len(ui),(256,))])/20
        loss = loss+torch.relu(b0+.06).square().mean()+torch.relu(1.3-bu).square().mean()*6
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step+1)%1000==0:
            print(step+1,float(loss),flush=True)
    save_barrier(output,barrier,dict(source_actor_sha256=sha256(actor),
                 initialization='supervised from development grid and region samples',
                 source_cells_sha256=sha256(cells)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cells',type=Path)
    p.add_argument('actor',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    fit(args.cells,args.actor,args.output)
