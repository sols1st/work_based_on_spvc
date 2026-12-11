"""Refine a straight-road neural barrier using robust successor boxes near its boundary."""
import argparse
import math
from pathlib import Path

import numpy as np
import torch

from Aebs.lane_keeping.learned_sbc import (
    load_sbc_checkpoint, raw, save_barrier, sha256, unsafe_boxes)
from Aebs.lane_keeping.policy import load_actor
from Aebs.lane_keeping.train_joint import prepare, successor_raw
from Aebs.lane_keeping.sbc import next_states_for_errors
from Aebs.lane_keeping import train_joint
from .spvt_task_own_barrier import configure


def fit(actor_file, initial_barrier, output, radius, seed, epochs, weight, point_successors=False, feedback=None):
    configure(math.pi/6)
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    actor = load_actor(actor_file).requires_grad_(False)
    barrier, _ = load_sbc_checkpoint(initial_barrier)
    barrier = barrier.float()
    opt = torch.optim.Adam(barrier.parameters(), lr=.00004)
    edges = torch.linspace(-1.,1.,241)
    grid = torch.cartesian_prod(edges,edges)
    if feedback is not None:
        with np.load(feedback) as data:
            probe = torch.from_numpy(data['states']).float()
            witnesses = torch.from_numpy(data['actual_witnesses'][:, :2]).float()
        jitter = (torch.rand(len(witnesses),512,2)-.5)*.02
        extra = (witnesses[:,None]+jitter).reshape(-1,2)
        grid = torch.cat((grid,probe,witnesses,extra))
    bounds = torch.tensor([.6/.85,math.radians(7)/.30])
    initial = (torch.rand(20000,2)*2-1)*bounds
    sides = torch.cartesian_prod(torch.linspace(-1.3,1.3,1000),torch.tensor([1.,-1.]))
    faces = torch.cartesian_prod(torch.tensor([.8/.85,-.8/.85]),torch.linspace(-1.3,1.3,1000))
    ul, uh = train_joint.unsafe_boxes(24,torch.float32)
    unsafe = torch.cat((sides,faces,ul,uh,(ul+uh)*.5))
    torch_rng = torch.Generator().manual_seed(seed)
    error = torch.cartesian_prod(torch.linspace(-radius,radius,3),torch.linspace(-radius,radius,3))
    for epoch in range(epochs):
        if epoch % 150 == 0:
            with torch.no_grad():
                b = raw(barrier,grid)
                near_level = (b - 1).abs().topk(4500, largest=False).indices
                relevant = grid[near_level]
                if feedback is not None:
                    relevant = torch.cat((relevant,witnesses,extra))
                if point_successors:
                    following = next_states_for_errors(actor,relevant,torch.zeros(len(relevant)),
                                                        error.expand(len(relevant),-1,-1))
                    drift = raw(barrier,following.flatten(0,1)).reshape(len(relevant),-1).amax(1)
                else:
                    lo, hi = prepare(actor,relevant,torch.zeros(len(relevant)),radius,4)
                    drift = torch.cat([successor_raw(barrier,l,h,'affine')
                                       for l,h in zip(lo.split(512),hi.split(512))])
                hard = torch.minimum(2.2-raw(barrier,relevant),drift+.2).topk(min(512,len(relevant))).indices
        ids = torch.cat((torch.randint(len(relevant),(128,),generator=torch_rng),
                         hard[torch.randint(len(hard),(128,),generator=torch_rng)]))
        current = raw(barrier,relevant[ids]) / 20
        if point_successors:
            upper = raw(barrier,following[ids].flatten(0,1)).reshape(len(ids),-1).amax(1) / 20
        else:
            upper = successor_raw(barrier,lo[ids],hi[ids],'ibp') / 20
        drift_loss = torch.minimum(.11-current,upper+.01).relu().square()
        b0 = raw(barrier,initial[torch.randint(len(initial),(384,))])/20
        bu = raw(barrier,unsafe[torch.randint(len(unsafe),(512,))])/20
        init_loss = (b0+.07).relu().square()
        unsafe_loss = (1.06-bu).relu().square()
        loss = (8*(init_loss.mean()+init_loss.max()+unsafe_loss.mean()+unsafe_loss.max())
                +weight*(drift_loss.mean()+drift_loss.max()))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(barrier.parameters(), 10.)
        opt.step()
        if (epoch+1)%300==0 or epoch+1==epochs:
            with torch.no_grad():
                print(epoch+1,float(raw(barrier,initial).max()),float(raw(barrier,unsafe).min()),
                      float(drift_loss.max()),flush=True)
            save_barrier(output,barrier,dict(source_actor_sha256=sha256(actor_file),
                         warm_start=str(initial_barrier),radius=radius,training_epochs=epoch+1,
                         seed=seed,training_dynamic_condition='sublevel_one'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('actor',type=Path)
    p.add_argument('initial_barrier',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--radius',type=float,required=True)
    p.add_argument('--seed',type=int,default=1209)
    p.add_argument('--epochs',type=int,default=4500)
    p.add_argument('--weight',type=float,default=1200.)
    p.add_argument('--point-successors',action='store_true')
    p.add_argument('--feedback',type=Path)
    args=p.parse_args()
    fit(args.actor,args.initial_barrier,args.output,args.radius,args.seed,args.epochs,args.weight,args.point_successors,args.feedback)
