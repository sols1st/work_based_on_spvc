"""Image-only straight-road refinement for the matched lane experiment."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import math
import multiprocessing
from pathlib import Path

import numpy as np
import torch

from . import lane_matched_evaluate as lane
from . import lane_paper_metrics as paper
from .lane_matched_data import write_json
from .lane_matched_native import sha

FOCAL = 96 / math.tan(math.radians(55) / 2)
PITCH = math.atan(.055)
HEIGHT = 1.25
ROWS = np.arange(99, 150)
RAY_Y = (ROWS - 96) / FOCAL
HEIGHT_FACTOR = (math.cos(PITCH) * RAY_Y + math.sin(PITCH)) / HEIGHT
DEV, CAL, TEST = 20261207011, 20261207012, 20261207013


def edge_estimate(pictures):
    """Back-project opposite outer lane edges; confidence checks image geometry."""
    band = pictures[:, ROWS]
    bright = (band.min(axis=-1) >= 219) & (band.max(axis=-1) - band.min(axis=-1) <= 23)
    left = bright.argmax(-1)
    right = 191 - bright[..., ::-1].argmax(-1)
    # Discard clipped edges, dashes and ambiguous widths before the line fit.
    w = (right - left + 1) / FOCAL
    ratio = w / (3.5 * HEIGHT_FACTOR)
    usable = (left >= 1) & (right <= 190) & (ratio > .94) & (ratio < 1.14)
    t = HEIGHT_FACTOR
    n = usable.sum(1)
    tm = np.sum(usable*t, 1) / np.maximum(n, 1)
    centered = t-tm[:,None]
    mid = ((left + right)*.5 + .5 - 96) / FOCAL
    mm = np.sum(usable*mid,1) / np.maximum(n,1)
    denom = np.sum(usable*centered**2,1)
    slope = np.sum(usable*centered*(mid-mm[:,None]),1)/np.maximum(denom,1e-12)
    intercept = mm - slope*tm
    theta = np.arctan(-intercept * math.cos(PITCH))
    e = -slope * np.cos(theta)
    fit_px = FOCAL * np.sqrt(np.sum(usable*(mid-intercept[:,None]-slope[:,None]*t)**2,1)/np.maximum(n,1))
    ok = (n >= 21) & (denom >= .01) & (fit_px <= .47) & (abs(theta) <= .24) & (abs(e) <= .82)
    obs = np.column_stack([e/.85,theta/.30]).astype('float32')
    return obs, ok


class RefinedCamera:
    def __init__(self, base, device, *, geometry=True, dino_weight=.1):
        self.base = lane.OwnCamera(base,device)
        self.geometry = geometry
        self.dino_weight = dino_weight
        self.used = self.total = 0

    def __call__(self,pictures,states):
        estimate, valid = edge_estimate(pictures) if self.geometry else (np.zeros((len(pictures),2),np.float32),np.zeros(len(pictures),bool))
        self.total += len(valid); self.used += int(valid.sum())
        y = torch.from_numpy(estimate)
        if self.dino_weight:
            raw = self.base.observation(pictures)
            y[valid] = (1-self.dino_weight)*y[valid] + self.dino_weight*raw[valid]
            y[~valid] = raw[~valid]
        elif not valid.all():
            y[~valid] = self.base.observation(pictures[~valid])
        # True state is used only to log residuals. It is not an input to u.
        nominal = torch.stack([states[:,0]/85,torch.deg2rad(states[:,1])/.30],1)
        def call(z): return self.base.actor(torch.cat([z,torch.zeros_like(z[:,:1])],1)).flatten()
        u = call(y)
        return u,(u-call(nominal))*30,y-nominal


def metrics(a, q=None):
    e = abs(a['states'][...,0])
    t = np.arange(e.shape[1])*.05
    end = e[:,(t >= 6)]
    out = dict(n=len(e),safe=int((~a['unsafe']).sum()),rmse_cm=float(a['rmse_cm'].mean()),
               end_p95_cm=float(np.quantile(e[:,160],.95)),end_median_cm=float(np.median(e[:,160])),
               p95_at_2s_cm=float(np.quantile(e[:,40],.95)), p95_at_10s_cm=float(np.quantile(e[:,-1],.95)),
               peak_after6_p95_cm=float(np.quantile(end.max(1),.95)),
               peak_after6_p95_through8_cm=float(np.quantile(e[:,120:161].max(1),.95)),
               strict_3cm=int((e[:,40:].max(1)<=3).sum()), strict_5cm=int((e[:,40:].max(1)<=5).sum()),
               mean_steering_change_deg=float(a['steering_change_deg'].mean()))
    if q is not None: out['in_tube']=int((a['observation_score'] <= q).sum())
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('arm',choices=['our-dev','ours','old','bound_gap','safety_loss','static'])
    p.add_argument('out',type=Path)
    p.add_argument('--device',default='cuda')
    p.add_argument('--workers',type=int,default=12)
    p.add_argument('--n',type=int,default=256)
    p.add_argument('--dino-weight',type=float,default=.1,help='DINO weight when the edge check passes; otherwise use DINO alone')
    a=p.parse_args()
    if not 0 <= a.dino_weight <= 1: p.error('DINO weight must be in [0,1]')
    torch.set_num_threads(3)
    a.out.mkdir(parents=True,exist_ok=False)
    if a.arm=='static':
        root=paper.SOURCE/'bank'
        out={}
        for part in ('development','test'):
            x=np.load(root/f'{part}.npz')['states_cm_degrees']
            im=np.load(root/f'{part}_rgb.npy',mmap_mode='r')
            y,ok = map(np.concatenate,zip(*(edge_estimate(im[i:i+128]) for i in range(0,len(im),128))))
            err = abs(y*np.array([85,math.degrees(.30)])-x)
            out[part]=[dict(n=int(k.sum()),mae_cm_deg=err[k].mean(0).tolist(),
                            p95_cm_deg=np.quantile(err[k],.95,axis=0).tolist())
                       for k in (ok,ok & (abs(x[:,0])<=10) & (abs(x[:,1])<=2))]
        write_json(a.out/'summary.json',out); print(out,flush=True); return
    sources={}
    if a.arm in ('ours','our-dev','old'):
        cam=RefinedCamera(paper.OWN,a.device,geometry=a.arm!='old',dino_weight=a.dino_weight)
        sources={x:sha(paper.OWN/x) for x in ('actor.pt','patch_projection.pt')}
    else:
        net, sel=paper.load_native(a.arm)
        sources={'native_checkpoint':sel['sha256']}
        cam=lane.NativeCamera(net)
    write_json(a.out/'protocol.json',dict(arm=a.arm,horizon=200,dt=.05,source=sources,
        script_sha256=sha(Path(__file__)),seeds=dict(dev=DEV,calibration=CAL,test=TEST),test_n=a.n,
        camera='existing shared live straight-road renderer',dino_weight_when_valid=a.dino_weight,registered_metrics='8 s absolute lateral P95 and 6–8 s per-trajectory peak P95'))
    q=None
    with ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        splits=[('dev',DEV,48)] if a.arm=='our-dev' else [('test',TEST,a.n)]
        if a.arm=='ours': splits.insert(0,('calibration',CAL,199))
        for phase,seed,n in splits:
            rows=lane.collect(cam,lane.initial(seed,n),pool,a.workers,64,phase,a.out if phase=='test' else None,horizon=200)
            np.savez_compressed(a.out/f'{phase}.npz',**rows)
            if phase=='calibration':
                rank=math.ceil(.95*(n+1)); q=float(np.sort(rows['observation_score'])[rank-1])
                write_json(a.out/'contract.json',dict(q=q,n=n,rank=rank,horizon=200,source=sources,
                                                    dino_weight_when_valid=a.dino_weight,calibration_sha256=sha(a.out/'calibration.npz')))
            else:
                m=metrics(rows,q)
                if isinstance(cam,RefinedCamera):
                    m.update(geometry_frames=cam.used,total_frames=cam.total)
                write_json(a.out/'summary.json',m); print(m,flush=True)


if __name__=='__main__':
    main()
