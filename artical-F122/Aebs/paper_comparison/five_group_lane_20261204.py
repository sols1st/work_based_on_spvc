"""Gray physical readout diagnostic and paired same-support lane verifier rerun."""
import argparse
import itertools
import math
from pathlib import Path
import time

import numpy as np
import torch

from . import lane_paper_metrics as paper
from .lane_matched_data import grayscale, write_json


def gray_probe(out):
    bank = paper.SOURCE / 'bank'
    rows = {}
    for split in ('train','development','test'):
        states = np.load(bank/f'{split}.npz')['states_cm_degrees']
        rgb = np.load(bank/f'{split}_rgb.npy',mmap_mode='r')
        assert len(states) == len(rgb)
        gray = np.concatenate([grayscale(rgb[i:i+256]) for i in range(0,len(rgb),256)])
        rows[split] = (gray.astype(np.float64),states.astype(np.float64))
    x,y = rows['train']; xd,yd = rows['development']; xt,yt = rows['test']
    scale = np.array([85,math.degrees(.30)])
    mu,sd = x.mean(0),x.std(0).clip(.01)
    x,xd,xt = ((u-mu)/sd for u in (x,xd,xt))
    y,yd = y/scale,yd/scale
    bias = y.mean(0)
    candidates = []
    for lam in (1.,10.,100.):
        w = np.linalg.solve(x.T@x+lam*np.eye(x.shape[1]),x.T@(y-bias))
        candidates.append((((xd@w+bias-yd)**2).mean(),lam,w))
    mse,lam,w = min(candidates,key=lambda r:r[0])
    pred = (xt@w+bias)*scale
    err = abs(pred-yt)
    out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(out/'gray_probe.npz',states_cm_deg=yt,estimate_cm_deg=pred)
    write_json(out/'gray_probe.json',dict(train=len(x),development=len(xd),holdout=len(xt),ridge=lam,dev_error=mse,
        mae_cm_deg=err.mean(0).tolist(),p95_cm_deg=np.quantile(err,.95,axis=0).tolist(),
        scope='New directly supervised ridge diagnostic on native 16x8 inputs, not an original SPVT state estimator'))


@torch.inference_mode()
def refined_prefix(out,radius,timeout):
    from Aebs.lane_keeping.policy import load_actor
    from Aebs.lane_keeping.learned_sbc import error_boxes, transitions
    from .spvt_task_own_barrier import configure
    from .lane_matched_native import sha
    configure(math.pi/6)
    actor_path = paper.OWN/'actor.pt'
    actor = load_actor(actor_path).double().requires_grad_(False)
    errors = error_boxes(radius,4)
    limit = torch.tensor([.8/.85,1.],dtype=torch.float64)-1e-9
    scale = torch.tensor([85.,math.degrees(.30)],dtype=torch.float64)
    initial = paper.lane.initial(paper.AUDIT_SEED,paper.AUDIT_N)
    ids = np.arange(len(initial))
    l = h = torch.tensor(initial,dtype=torch.float64)/scale
    prefix = np.zeros(len(initial),dtype=int)
    started = time.monotonic()
    step = 0
    while len(ids) and step < 200 and time.monotonic()-started < timeout:
        mid = (l+h)/2
        bounds = []
        for first,second in itertools.product((False,True),repeat=2):
            mask = torch.tensor([first,second])
            xl = torch.where(mask,mid,l); xh = torch.where(mask,h,mid)
            bounds.extend(transitions(actor,xl,xh,0.,el,eh,'affine') for el,eh in errors)
        lows,highs = [torch.stack(x) for x in zip(*bounds)]
        l,h = lows.amin(0),highs.amax(0)
        ok = ((l>=-limit)&(h<=limit)).all(dim=1)
        if time.monotonic()-started >= timeout:
            break
        step += 1
        ids = ids[ok.numpy()]; prefix[ids] = step
        l,h = l[ok],h[ok]
    out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(out/'prefix.npz',initial=initial,prefix=prefix)
    write_json(out/'summary.json',dict(radius=radius, per_step_state_parts=4, error_splits=4,
        n=len(initial), steps=paper.certification_rows(prefix),elapsed_s=time.monotonic()-started,
        timeout_s=timeout,last_completed_step=step,actor_sha256=sha(actor_path),
        scope='Common-support affine reachability; subdivide the state enclosure, then merge after each step. Numerical float64. Noncertified is unresolved.'))



@torch.inference_mode()
def native_action(out):
    from .precision_adapters import interval
    model, selection = paper.load_native('bound_gap')
    model = model.double().eval()
    data = paper.SOURCE/'evaluation_native'
    out.mkdir(parents=True,exist_ok=False)
    rows={}
    for split in ('calibration','test'):
        samples = np.load(data/f'spvt_{split}.npz')
        actual = samples['actions'].astype(np.float64)
        states = torch.tensor(samples['states'][:,:-1].reshape(-1,2),dtype=torch.float64)
        lower,upper,center = [],[],[]
        for x in states.split(512):
            z = x.new_full((len(x),10),.8)
            lo,hi = interval(model.generator.model,torch.cat((-z,x),1),torch.cat((z,x),1))
            lo,hi = interval(model.controller.network,lo,hi)
            lower.append(lo.flatten().clamp(-1,1)); upper.append(hi.flatten().clamp(-1,1))
            center.append(model(torch.zeros_like(z),x).flatten().clamp(-1,1))
        lo,hi,mid = (30*torch.cat(v).numpy().reshape(actual.shape) for v in (lower,upper,center))
        assert (lo <= mid+1e-8).all() and (mid <= hi+1e-8).all()
        actual *= 30
        outside = np.maximum(lo-actual,actual-hi)>1e-4
        rows[split] = dict(n=len(actual),frames=actual.size,frame_in=int((~outside).sum()),
            whole_in=int((~outside.any(1)).sum()),mean_outer_width_deg=float((hi-lo).mean()),
            p95_outer_width_deg=float(np.quantile(hi-lo,.95)))
        np.savez_compressed(out/f'{split}.npz',lower=lo,upper=hi,actual=actual,center=mid)
    write_json(out/'summary.json',dict(rows=rows, checkpoint_sha256=selection['sha256'],
        scope='Float64 IBP of full native latent box [-.8,.8]^10 at recorded states; outside an outer enclosure demonstrates mismatch up to numerical tolerance, inside does not establish exact generator support membership.'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['gray','refined-prefix','native-action'])
    p.add_argument('output',type=Path)
    p.add_argument('--radius',type=float,default=.20495843887329102)
    p.add_argument('--timeout',type=float,default=300.)
    a=p.parse_args(); torch.set_num_threads(4)
    if a.mode=='gray': gray_probe(a.output)
    elif a.mode=='native-action': native_action(a.output)
    else: refined_prefix(a.output,a.radius,a.timeout)


if __name__=='__main__':
    main()
