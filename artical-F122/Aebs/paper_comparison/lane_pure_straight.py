"""Pure neural, camera-only straight-lane experiment with matched 200-step replay."""
import argparse
import hashlib
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import lane_matched_evaluate as lane
from .lane_matched_data import write_json
from .lane_matched_native import sha
from .lane_neural_head import BANK, ConvHead, FORMAT, load_backbone, targets, tokens_of, errors_cm_deg
from .lane_neural_head_eval import NeuralHeadCamera
from .lane_tail_refinement import DEV, CAL, TEST, metrics
from Aebs.lane_keeping.policy import DeterministicActor

OUT = Path('results/lane_pure_straight_A_1209')


def features(device):
    backbone, weights = load_backbone(device)
    evidence = {}
    torch.backends.cuda.matmul.allow_tf32 = False
    for part in ('development', 'test', 'train'):
        labels = np.load(BANK / (part + '.npz'))
        images = np.load(BANK / (part + '_rgb.npy'), mmap_mode='r')
        dest = OUT / (part + '_tokens.npy')
        if part == 'train':
            # Local CPU re-rendering differs in some edge pixels across platforms.
            # Keep matching rows and replace affected rows using the archived source RGB.
            mismatch=np.load(OUT/'local_render_mismatch_ids.npy')
            store=np.load(dest,mmap_mode='r+')
            def difference(idx):
                actual=tokens_of(backbone,images[idx],device).cpu().numpy()
                return np.abs(store[idx].astype('float32')-actual)
            good=np.setdiff1d(np.arange(len(store)),mismatch)
            idx=good[np.linspace(0,len(good)-1,64,dtype=int)]
            diff=difference(idx)
            if diff.mean()>.005 or diff.max()>.1:
                # Use the original server bank for every row when cached alignment is uncertain.
                mismatch = np.arange(len(store))
                good = np.empty(0, dtype=int)
            for first in range(0,len(mismatch),48):
                ids=mismatch[first:first+48]
                rgb=images[ids]
                assert all(hashlib.sha256(im.tobytes()).hexdigest()==labels['rgb_sha256'][i]
                           for im,i in zip(rgb,ids))
                store[ids]=tokens_of(backbone,rgb,device).cpu().numpy().astype('float16')
            store.flush()
            evidence[part]=dict(n=len(store),reused=len(good),reextracted=len(mismatch),
                                sampled_matches=len(idx),mean_diff=float(diff.mean()),max_diff=float(diff.max()))
            continue
        tmp = dest.with_suffix('.partial.npy')
        store = np.lib.format.open_memmap(tmp, mode='w+', dtype='float16', shape=(len(images), 256, 384))
        for first in range(0, len(images), 48):
            batch = np.array(images[first:first+48])
            if any(hashlib.sha256(img.tobytes()).hexdigest() != h for img,h in zip(batch,labels['rgb_sha256'][first:first+48])):
                raise ValueError('registered image changed')
            store[first:first+len(batch)] = tokens_of(backbone, batch, device).cpu().numpy().astype('float16')
        store.flush()
        tmp.rename(dest)
        evidence[part] = dict(n=len(images), rgb_verified=len(images))
        print('extracted', part, flush=True)
    write_json(OUT / 'features.json', dict(splits=evidence, dino_sha256=sha(weights)))


def predict(head, tok, device):
    with torch.inference_mode():
        return torch.cat([head(torch.tensor(tok[i:i+64],device=device).float()).cpu()
                          for i in range(0,len(tok),64)])


def head_fit(device):
    torch.manual_seed(261)
    tr, dev = [np.load(OUT / (s+'_tokens.npy'), mmap_mode='r') for s in ('train','development')]
    y, vy = [targets(np.load(BANK / (s+'.npz'))['states_cm_degrees']) for s in ('train','development')]
    head=ConvHead().to(device)
    epochs, batch = 30, 96
    opt=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.0001)
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,.001,total_steps=epochs*math.ceil(len(tr)/batch),pct_start=.1)
    best, history=float('inf'), []
    for epoch in range(epochs):
        head.train()
        for idx in torch.randperm(len(y)).split(batch):
            pred=head(torch.tensor(tr[idx.numpy()],device=device).float())
            loss=(pred-y[idx].to(device)).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            schedule.step()
        head.eval()
        score=float((predict(head,dev,device)-vy).square().mean())
        history.append(score)
        if score < best:
            best=score
            torch.save(dict(format=FORMAT,state_dict={k:v.detach().cpu() for k,v in head.state_dict().items()},
                            epoch=epoch+1),OUT/'head.pt')
        print('epoch',epoch+1,score,flush=True)
    head.load_state_dict(torch.load(OUT/'head.pt',map_location='cpu')['state_dict'])
    static={}
    for part in ('development','test'):
        y=targets(np.load(BANK/(part+'.npz'))['states_cm_degrees'])
        pred=predict(head,np.load(OUT/(part+'_tokens.npy'),mmap_mode='r'),device)
        err=errors_cm_deg(pred,y)
        static[part]=dict(mae_cm_deg=err.mean(0).tolist(),p95_cm_deg=torch.quantile(err,.95,dim=0).tolist())
    write_json(OUT/'head_fit.json',dict(seed=261,epochs=epochs,development_mse=history,
                                       chosen_epoch=int(np.argmin(history))+1, static=static,head_sha256=sha(OUT/'head.pt')))


def actor_fit():
    # Learn an odd, bias-free turn law in the existing actor checkpoint format.
    # A zero padding column preserves compatibility with the existing straight-road verifier.
    torch.manual_seed(9621)
    net=nn.Sequential(nn.Linear(3,24),nn.Tanh(),nn.Linear(24,16),nn.Tanh())
    actor=DeterministicActor(net,nn.Linear(16,1))
    for layer in (net[0],net[2],actor.action_net):
        nn.init.zeros_(layer.bias)
        layer.bias.requires_grad_(False)
    with torch.no_grad():
        net[0].weight[:,2].zero_()
    opt=torch.optim.Adam(actor.parameters(),lr=.003)
    for step in range(900):
        x=torch.rand(512,2)*2-1
        # Supervised initialization from a damped reference for the stated vehicle model.
        u=(-(2.3*x[:,0]*.85 + 2.1*5*x[:,1]*.30)*2.5/(5**2*math.pi/6)).clamp(-1,1)
        obs=torch.cat([x,torch.zeros_like(x[:,:1])],1)
        loss=(actor(obs).flatten()-u).square().mean()
        opt.zero_grad(); loss.backward();opt.step()
    opt=torch.optim.Adam(actor.parameters(),lr=.00045)
    for step in range(360):
        e,psi=(torch.rand(128,2)*2-1).T
        e=e*.60;psi=psi*math.radians(7)
        last=None; loss=0.
        for t in range(50):
            noise=torch.randn(len(e),2)*torch.tensor([.013,.011])
            z=torch.stack([e/.85+noise[:,0],psi/.30+noise[:,1],torch.zeros_like(e)],1)
            u=actor(z).flatten()
            e,psi=e+.25*torch.sin(psi),psi+.1*torch.tan(u*(math.pi/6))
            loss=loss+(e.square()*(8 if t<35 else 22)+psi.square()+.025*u.square()).mean()
            if last is not None: loss=loss+3.*(u-last).square().mean()
            last=u
        opt.zero_grad();(loss/50).backward();opt.step()
    torch.save(dict(format='lane_keeping_actor_v1',policy_net=net.state_dict(),
                    action_net=actor.action_net.state_dict(),observation_dim=3,action_dim=1),OUT/'actor.pt')


def evaluate(device):
    from . import lane_paper_metrics as paper
    cam=NeuralHeadCamera(OUT/'head.pt',OUT/'actor.pt',device)
    registered=Path('results/lane_tail_spvt_bound_20261207/test.npz')
    report={}
    with ProcessPoolExecutor(10) as pool:
        for phase,n,seed in [('dev',48,DEV),('calibration',199,CAL),('test',256,TEST)]:
            starts=lane.initial(seed,n)
            if phase=='test':
                np.testing.assert_array_equal(starts,np.load(registered)['states'][:,0])
            rows=lane.collect(cam,starts,pool,10,48,phase,horizon=200)
            np.savez_compressed(OUT/(phase+'.npz'),**rows)
            if phase=='calibration':
                q=float(np.sort(rows['observation_score'])[189])
                write_json(OUT/'contract.json',dict(q=q,n=n,rank=190,head_sha256=sha(OUT/'head.pt'),
                                                   actor_sha256=sha(OUT/'actor.pt'),horizon=200))
            if phase=='test':
                report[phase]=metrics(rows,q)
                report['spvt']=metrics(dict(np.load(registered)))
                report['spvt_test_sha256']=sha(registered)
            elif phase=='dev': report[phase]=metrics(rows)
    write_json(OUT/'summary.json',report)
    paper.OWN=OUT
    paper.cell_invariant(OUT/'certificate',q,128,2)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['features','head','actor','evaluate'])
    p.add_argument('--device',default='cuda')
    a=p.parse_args()
    torch.set_num_threads(2)
    if a.stage=='actor': actor_fit()
    else: {'features':features,'head':head_fit,'evaluate':evaluate}[a.stage](a.device)
