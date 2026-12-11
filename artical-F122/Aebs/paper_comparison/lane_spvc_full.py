"""Straight-road task adapter for the released SPVC learning and SBC loop."""
import argparse
import hashlib
import math
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from Combined_network.model import SubNet
from cGAN.taxi_models_and_data import AebsMLPGenerator
from . import aebs_release_preprocess as preprocess
from . import lane_matched_evaluate as lane
from .lane_matched_data import write_json
from .lane_matched_native import pid_target, sha
from .lane_tail_refinement import TEST, metrics

BANK = Path('results/lane_matched_complete_20261125/bank')
OUT = Path('results/lane_threeway_20261210/spvc')
SCALE = np.array([85., math.degrees(.30)])
SEED = 20261210001
PUBLISHED_PREPROCESS = Path('results/aebs_matched_complete_20261125/upstream/Aebs/connect/downSample.py')


def published_reader():
    preprocess.init_reader(PUBLISHED_PREPROCESS)


def format_pixels(image):
    return preprocess.process_image(Image.fromarray(image)).reshape(1024)


def gray(image):
    return format_pixels(image) * 2 - 1


def render_gray(states):
    from .lane_matched_data import render
    return np.stack([gray(im) for im in render(states)])


class LaneSPVC(nn.Module):
    def __init__(self):
        super().__init__()
        self.gen_net = AebsMLPGenerator(4, 2)
        self.state_net = SubNet([1024, 256, 64, 2])
        self.controller_net = nn.Sequential(nn.Linear(2, 64), nn.Tanh(), nn.Linear(64, 64),
                                            nn.Tanh(), nn.Linear(64, 1))

    def controller_input(self, z, states):
        return self.state_net(self.gen_net(z, states).flatten(1))

    def forward(self, z, states):
        return self.controller_net(self.controller_input(z, states))


def fit(device):
    OUT.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(SEED)
    published_reader()
    write_json(OUT/'protocol.json', dict(seed=SEED, rounds=101, generator_epochs=500,
        head_epochs=50, anchor_epochs=50, source={s:sha(BANK/(s+'.npz'))
         for s in ('train','development','test')}, preprocess_sha256=sha(PUBLISHED_PREPROCESS),
        nominal_anchor='original SPVT straight-road reference action, trained through the semantic interface',
        matched_test_seed=TEST, matched_test_count=256,
        stochastic_model='uniform additive normalized state perturbation, 5% of modeled span, z=0 nominal',
        evaluation='common live RGB plant with no added process noise'))
    with np.load(BANK/'train.npz') as d:
        states = torch.tensor(d['states_cm_degrees'], device=device)
        images = np.load(BANK/'train_rgb.npy', mmap_mode='r')
        for image, digest in zip(images,d['rgb_sha256']):
            if hashlib.sha256(image.tobytes()).hexdigest()!=digest:
                raise ValueError('registered image hash mismatch')
    with ProcessPoolExecutor(12, initializer=published_reader) as pool:
        pixels = torch.tensor(np.stack(list(pool.map(gray, images, chunksize=64))), device=device)
    model = LaneSPVC().to(device)
    x = states / states.new_tensor(SCALE)
    target = pid_target(states)
    for name, epochs in [('generator',500),('head',50),('anchor',50)]:
        net = dict(generator=model.gen_net, head=model.state_net, anchor=model.controller_net)[name]
        opt = torch.optim.Adam(net.parameters(), lr=1e-4 if name != 'anchor' else .001)
        for epoch in range(epochs):
            for ids in torch.randperm(len(x), device=device).split(128):
                if name == 'generator':
                    z = torch.randn(len(ids),4,device=device)
                    error = net(z,x[ids]).flatten(1) - pixels[ids]
                elif name == 'head':
                    z = torch.rand(len(ids),4,device=device)*2-1
                    with torch.no_grad():
                        generated = model.gen_net(z,x[ids]).flatten(1)
                    error = net(generated)-x[ids]
                else:
                    error = net(x[ids]).clamp(-1,1)-target[ids]
                loss = error.square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            if (epoch+1)%25 == 0:
                print(name,epoch+1,float(loss),flush=True)
        net.requires_grad_(False)
    torch.save(model.state_dict(),OUT/'pre_synthesis.pt')


class LaneStochasticModel:
    def __init__(self):
        from Aebs.system.env import Aebs, Box
        hi = np.array([1.3,1.3])
        self.observation_space = Box(-hi,hi)
        self.action_space = Box(np.array([-1.]), np.array([1.]))
        initial = np.array([60.,7.])/SCALE
        self.init_spaces = [Box(-initial,initial)]
        edge = 80./85.
        self.unsafe_spaces = [Box(np.array([edge,-1.3]),hi), Box(-hi,np.array([-edge,1.3])),
                              Box(np.array([-edge,1.]),np.array([edge,1.3])),
                              Box(np.array([-edge,-1.3]),np.array([edge,-1.]))]
        self.space_split = self.train_space_split = np.array([100,100])
        self.noise = 2*hi*.05
        self.noise_bounds = (-self.noise,self.noise)
        self.integrate_noise = Aebs.integrate_noise.__get__(self)

    @staticmethod
    def v_next(states, actions):
        e, psi = states.T
        u = actions.flatten().clamp(-1,1)
        return torch.stack([e+(25./85.)*torch.sin(.30*psi),
                            psi+(.10/.30)*torch.tan((math.pi/6)*u)],1)


def synthesize():
    from Aebs.VT.train import VTLearner
    from Aebs.VT.verify import VTVerifier
    from Aebs.VT.loop import Loop
    torch.manual_seed(SEED)
    model = LaneSPVC()
    model.load_state_dict(torch.load(OUT/'pre_synthesis.pt',map_location='cpu'))
    model.gen_net.requires_grad_(False)
    model.state_net.requires_grad_(False)
    env = LaneStochasticModel()
    learner = VTLearner([2,16,8,1],env,2.,4.,.1,1.,.95,p_net=model)
    verifier = VTVerifier(learner,env,learner.create_bounded_module(learner.l_model),
                          batch_size=2048,reach_prob=.9,fail_check_fast=True)
    loop = Loop(learner,verifier,env,jitter_grid=env.space_split,soft_constraint=False)
    rows = []
    train, check = loop.train, verifier.check_dec_cond
    latest = {}
    best = -math.inf

    def capture(k):
        result = check(k)
        latest.update(native_decrease_pass=bool(result[0]),hard_violations=int(result[1]),
                      source_checked_states=result[2].get('checked_states_after_legacy_filter'),
                      initial_upper=float(verifier.compute_bound_init(env.space_split)[1]),
                      unsafe_lower=float(verifier.compute_bound_unsafe(env.space_split)[0]),
                      domain_min=float(verifier.compute_bound_domain(env.space_split)[0]))
        return result

    def record(model_type, *args, **kwargs):
        nonlocal best
        if model_type == 'p':
            row = dict(iteration=loop.iter, **latest)
            snapshot = dict(policy=model.state_dict(),barrier=learner.l_model.state_dict())
            if row['native_decrease_pass'] and row['unsafe_lower'] > row['initial_upper'] and row['initial_upper'] >= row['domain_min']:
                row['native_score'] = 1-(row['initial_upper']-row['domain_min'])/(row['unsafe_lower']-row['domain_min'])
                if row['native_score'] > best:
                    best = row['native_score']
                    torch.save(snapshot,OUT/'best_pair.pt')
            rows.append(row)
            torch.save(snapshot,OUT/'last_pair.pt')
            write_json(OUT/'rounds.json',rows)
            if len(rows)==101:
                return None
        return train(model_type,*args,**kwargs)

    verifier.check_dec_cond = capture
    loop.train = record
    loop.run(3600)
    selected = 'best_pair.pt' if np.isfinite(best) else 'last_pair.pt'
    write_json(OUT/'selection.json',dict(rounds=len(rows),selected=selected,checkpoint_sha256=sha(OUT/selected),
        native_decrease_pass=sum(r['native_decrease_pass'] for r in rows),
        separated=sum(r['unsafe_lower']>r['initial_upper'] for r in rows),
        scored=sum('native_score' in r for r in rows),best_score=best if np.isfinite(best) else None))


class Camera:
    def __init__(self, model, pool):
        self.model, self.pool = model,pool

    @torch.inference_mode()
    def __call__(self,pictures,states):
        # Measurements only. Ground truth is used after the action to log residuals.
        pixels = np.concatenate(list(self.pool.map(preprocess_gray_chunk,np.array_split(pictures,8))))
        y = self.model.state_net(torch.from_numpy(pixels))
        u = self.model.controller_net(y).clamp(-1,1).flatten()
        nominal = states / states.new_tensor(SCALE)
        return u,(u-self.model.controller_net(nominal).clamp(-1,1).flatten())*30,y-nominal


def preprocess_gray_chunk(images):
    return np.stack([gray(im) for im in images])


@torch.no_grad()
def audit_stochastic(model, candidate, selection):
    """Search for a positive drift with lower bounds on the complete noise expectation."""
    from Aebs.VT.utils import MLP
    from Aebs.experiments.audit_upstream_native_drift import cells
    import torch.nn.functional as F

    if not selection['scored']:
        return dict(status='no_jointly_accepted_region_and_drift_candidate')
    row = next(r for r in lane.read(OUT/'rounds.json') if r.get('native_score')==selection['best_score'])
    barrier = MLP([2,16,8,1],activation='tanh',square_output=True).double().eval()
    barrier.load_state_dict(torch.load(candidate,map_location='cpu')['barrier'])
    model = model.double()
    edge = torch.linspace(-1.3,1.3,121,dtype=torch.float64)
    x = torch.cartesian_prod(edge,edge)
    x = x[(x[:,0].abs()<80/85)&(x[:,1].abs()<1)]
    low, high = cells(12)
    sigma = x.new_tensor(LaneStochasticModel().noise)
    scores, nominal, values = [], [], []
    for batch in x.split(256):
        nxt=LaneStochasticModel.v_next(batch,model(batch.new_zeros((len(batch),4)),batch))
        b=barrier(batch).flatten()
        mid=nxt[:,None]+(low+high)*.5*sigma
        score=barrier(mid.flatten(0,1)).reshape(len(batch),-1).mean(1)-b
        scores.append(torch.where(b<row['unsafe_lower'],score,-torch.inf))
        nominal.append(nxt)
        values.append(b)
    score, nominal, values = map(torch.cat,(scores,nominal,values))
    for idx in score.topk(min(len(score),40)).indices:
        if score[idx] <= 0:
            break
        for n in (32,64,128):
            low,high=cells(n)
            # Propagate the last activation exactly as implemented in the native barrier.
            lo,hi=nominal[idx]+low*sigma,nominal[idx]+high*sigma
            for i, layer in enumerate(barrier.layers):
                pos,neg=layer.weight.clamp_min(0),layer.weight.clamp_max(0)
                lo,hi=(F.linear(lo,pos,layer.bias)+F.linear(hi,neg),
                       F.linear(hi,pos,layer.bias)+F.linear(lo,neg))
                if i<len(barrier.layers)-1:
                    lo,hi=lo.tanh(),hi.tanh()
            floors=F.softplus(lo)
            drift=float(floors.mean()-values[idx])
            if drift > 1e-7:
                return dict(status='positive_expected_drift',state_normalized=x[idx].tolist(),
                            drift_lower=drift,noise_cells=n*n)
    return dict(status='no_witness_in_search',maximum_midpoint_drift=float(score.max()))


def evaluate(anchor=False):
    selection=lane.read(OUT/'selection.json')
    model = LaneSPVC().eval()
    if anchor:
        candidate = OUT/'pre_synthesis.pt'
        model.load_state_dict(torch.load(candidate,map_location='cpu'))
    else:
        candidate = OUT/selection['selected']
        assert sha(candidate)==selection['checkpoint_sha256']
        model.load_state_dict(torch.load(candidate,map_location='cpu')['policy'])
        audit = audit_stochastic(model, candidate, selection)
        write_json(OUT/'independent_sbc_audit.json',audit)
        model.float()
    init=lane.initial(TEST,256)
    registered=Path('results/lane_tail_spvt_bound_20261207/test.npz')
    np.testing.assert_array_equal(init,np.load(registered)['states'][:,0])
    with ProcessPoolExecutor(12,mp_context=multiprocessing.get_context('spawn'),initializer=published_reader) as pool:
        cam=Camera(model,pool)
        rows=lane.collect(cam,init,pool,12,64,'spvc',horizon=200)
        images=np.load(BANK/'test_rgb.npy',mmap_mode='r')
        with torch.inference_mode():
            predicted=torch.cat([model.state_net(torch.from_numpy(pixels))
                                 for pixels in pool.map(preprocess_gray_chunk,np.array_split(images,40))]).numpy()
    suffix = '_anchor' if anchor else ''
    np.savez_compressed(OUT/f'test{suffix}.npz',**rows)
    errors=abs(predicted*SCALE-np.load(BANK/'test.npz')['states_cm_degrees'])
    write_json(OUT/f'summary{suffix}.json',dict(closed_loop=metrics(rows),static_mae_cm_deg=errors.mean(0).tolist(),
                                      static_p95_cm_deg=np.quantile(errors,.95,axis=0).tolist(),
                                      paired_spvt_test_sha256=sha(registered)))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('fit','synthesize','evaluate','anchor'))
    cli.add_argument('--device',default='cuda')
    cli.add_argument('--output', type=Path, default=OUT)
    args=cli.parse_args()
    OUT = args.output
    torch.set_num_threads(4)
    if args.stage=='fit':
        fit(args.device)
    else:
        {'synthesize':synthesize,'evaluate':evaluate,'anchor':lambda: evaluate(anchor=True)}[args.stage]()
