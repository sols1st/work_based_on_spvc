"""Compare frozen AEBS policies under the upstream additive uniform law."""
import argparse
import json
import math
from pathlib import Path

import h5py
import numpy as np
from scipy.stats import beta
import torch

from .aebs_matched_evaluate import native_components
from .aebs_matched_data import write_json
from .aebs_matched_native import sha
from Aebs.experiments.native_spvc_camera_cross import robust_policy


N, STEPS = 10000, 400
SEED = 202611300511
MATCHED = Path('results/aebs_matched_complete_20261125')
H5 = Path('Aebs/data/Downsampled.h5')
ORIGINAL = Path('results/aebs_original_random_sbc_20261117/alternating')
FACTORS = (.01, .03, .05)


def read(path):
    return json.loads(path.read_text())


def lower_bound(k, n, alpha=.05):
    return float(beta.ppf(alpha, k, n-k+1)) if k else 0.


def upper_bound(k, n, alpha=.05):
    return float(beta.ppf(1-alpha, k+1, n-k)) if k < n else 1.


def load(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def models(device):
    from cGAN.taxi_models_and_data import AebsMLPGenerator
    from Combined_network.model import SubNet
    from stable_baselines3 import PPO
    from Combined_network.model import CombinedPolicyNetwork
    from Aebs.vision_sls.model import VisionSLSPolicy

    with h5py.File(H5) as data:
        d = data['y_train'][:].astype(np.float32)
    domain = np.array([[d.min(), 0.], [d.max(), 3.]])
    scale = float(d.std())
    gen_path = Path('Aebs/cGAN/mlp_supervised_ld4/mlp_supervised.pth')
    head_path = Path('Aebs/controller/state_net_trained.pth')
    ppo_path = Path('Aebs/controller/best_model/best_model.zip')
    ppo = PPO.load(ppo_path, device='cpu').policy
    gen, head = AebsMLPGenerator(4, 1), SubNet([1024, 256, 64, 1])
    gen.load_state_dict(load(gen_path))
    head.load_state_dict(load(head_path))
    old = load(ORIGINAL / 'best.pt')
    policy = CombinedPolicyNetwork(ppo.mlp_extractor.policy_net, ppo.action_net)
    policy.load_state_dict({key[len('controller_net.'):]:value for key, value in old['policy'].items()
                            if key.startswith('controller_net.')})
    native = VisionSLSPolicy(policy, scale)
    package = MATCHED / 'own_synthesis/package'
    ours = robust_policy(load(package / 'policy.pt'), load(package / 'observation.pt')['distance_scale_m'])

    meta = read(MATCHED / 'data_protocol.json')
    ref = MATCHED / 'upstream/Aebs'
    matched_pair = MATCHED / read(MATCHED / 'synthesis.json')['selected']
    matched, _, _, error = native_components(meta['train_distance_scale_m'],
                    ref / 'controller/best_model/best_model.zip', matched_pair,
                    ref / 'controller/state_net_trained.pth', ref / 'cGAN/mlp_supervised_ld4/mlp_supervised.pth')
    checkpoint_list = [H5, ppo_path, gen_path, head_path, ORIGINAL / 'best.pt', matched_pair,
                       package / 'policy.pt', package / 'observation.pt']
    checkpoints = {str(p):sha(p) for p in checkpoint_list}
    arms = {'spvc_source_reproduction':native, 'spvc_24k':matched, 'ours':ours}
    for module in [gen, head, *arms.values()]:
        module.to(device).eval().requires_grad_(False)
    return gen, head, arms, scale, domain, checkpoints, error


@torch.inference_mode()
def simulate(gen, head, actor, scale, initial, noise, domain, clipped):
    """Label first observed unsafe visit and first exit; never assume an exit is safe."""
    device = actor.C.device
    x = torch.as_tensor(initial, dtype=torch.float64, device=device).clone()
    lo, hi = torch.tensor(domain, dtype=x.dtype, device=device)
    flags = torch.zeros(len(x), dtype=torch.int8, device=device)
    steps = torch.full((len(x),), STEPS, dtype=torch.int32, device=device)
    z = torch.zeros((len(x), 4), device=device)
    # The same physical state noise goes into every arm before optional domain closure.
    for k, xi in enumerate(noise):
        ids = torch.where(flags == 0)[0]
        if not len(ids):
            break
        d, v = x[ids].T
        pixels = gen(z[:len(ids)], (d / scale).float()[:, None])
        d_generator = head(pixels.flatten(1)).flatten() * scale
        a = actor.forward_observation((d_generator / actor.distance_scale_m)[:, None], v.float())
        nxt = torch.column_stack((d-.05*v, (v-.05*a.flatten()).clamp(0,3)))
        nxt = nxt + torch.as_tensor(xi, dtype=x.dtype, device=device)[ids]
        if clipped:
            nxt = torch.minimum(torch.maximum(nxt, lo), hi)
        x[ids] = nxt
        d, v = nxt.T
        unsafe = (d >= 5.) & (d <= 6.) & (v >= .5) & (v <= 3.)
        outside = ((nxt < lo) | (nxt > hi)).any(dim=1)
        exiting, dangerous = ids[outside & ~unsafe], ids[unsafe]
        flags[exiting], flags[dangerous] = 1, 2
        steps[torch.cat((exiting, dangerous))] = k + 1
    return dict(initial=initial, terminal=x.cpu().numpy(), steps=steps.cpu().numpy(), flags=flags.cpu().numpy())


def summary(flags):
    n = len(flags)
    survivors, exits, unsafe = (int((flags == j).sum()) for j in range(3))
    # Combine two one-sided intervals to give joint 95% partial identification.
    return dict(n=n, inside_and_safe=survivors, first_exit=exits, unsafe_before_exit=unsafe,
                finite_horizon_safety_bounds_confidence_95=[lower_bound(survivors,n,.025),
                                                            1-lower_bound(unsafe,n,.025)],
                safe_without_exit_upper_95=upper_bound(survivors,n),
                verified_meaning='lower treats exits as failures, upper allows all exits to remain safe')


def camera_evidence():
    base = MATCHED / 'evaluation'
    cal = []
    report = {}
    for arm in ('ours', 'spvc'):
        with np.load(base / ('clean__' + arm + '__calibration.npz')) as d:
            cal_scores = d['scores']
        with np.load(base / ('clean__' + arm + '__test.npz')) as d:
            test_scores, outcome = d['scores'], d['outcomes']
            if arm == 'ours':
                initial, appearance = d['initial'].copy(), d['appearance'].copy()
            elif not (np.array_equal(initial,d['initial']) and np.array_equal(appearance,d['appearance'])):
                raise ValueError('camera tests were not paired')
            q = float(np.sort(cal_scores)[math.ceil(.95*(len(cal_scores)+1))-1])
            tube = test_scores <= q
            unsafe = outcome == 'unsafe'
            witness = np.flatnonzero(tube & unsafe)
            calibrated = int(tube.sum())
            report[arm] = dict(q_m=q, n=len(tube), in_tube=calibrated, unsafe_in_tube=len(witness),
                               in_tube_lower_95=lower_bound(calibrated,len(tube)),
                               first_inside_tube_unsafe_trace_index=int(witness[0]) if len(witness) else None,
                               weights=sha(base/('clean__'+arm+'__test.npz')))
    audit = base / 'clean_sbc_repair_verified/interval_audit/report.json'
    data = read(audit)
    if not data['continuous_state_numerical_interval_pass']:
        raise ValueError('camera tube is not independently verified')
    if abs(data['envelope_radius_at_10m']-report['ours']['q_m'])>1e-7:
        raise ValueError('certificate radius does not match camera data')
    report['ours']['audit_sha256'] = sha(audit)
    report['ours']['certified_safe_probability_lower_95'] = report['ours']['in_tube_lower_95']
    return report


def fresh_camera(out):
    from .aebs_intuitive_evaluate import collect
    out.mkdir(parents=True, exist_ok=False)
    _, _, arms, _, _, hashes, _ = models('cpu')
    base = MATCHED / 'evaluation'
    rank_audit = Path('results/journal_safety_20261129/aebs_rank485/report.json')
    audit = read(rank_audit)
    if not audit['continuous_state_numerical_interval_pass']:
        raise ValueError('the preregistered radius must have a matching completed audit')
    q485 = audit['envelope_radius_at_10m']
    if audit['source_policy_sha256'] != sha(MATCHED / 'own_synthesis/package/policy.pt'):
        raise ValueError('verification and policy weight identity differ')
    calibration_path = base / 'clean__spvc__calibration.npz'
    with np.load(calibration_path) as d:
        scores = d['scores']
        q_native = float(np.sort(scores)[math.ceil(.95*(len(scores)+1))-1])
    camera_path = base / 'clean_static.npz'
    with np.load(camera_path) as d:
        bank = dict(d)
    rng = np.random.default_rng(202611300512)
    n = 5000
    initial = rng.uniform([15.,2.5],[16.,3.],(n,2))
    appearance = rng.integers(0,12,n)
    write_json(out/'protocol.json',dict(n=n, seed=202611300512, thresholds={'ours':q485,'spvc':q_native},
               goal='frozen-view paired deployment test with no added state noise',
               camera_sha256=sha(camera_path), audit_sha256=sha(rank_audit),
               spvc_calibration_sha256=sha(calibration_path), weights=hashes))
    report = {}
    for name, policy, q in (('ours',arms['ours'],q485),('spvc',arms['spvc_24k'],q_native)):
        values = collect(policy,bank,bank[name]/policy.distance_scale_m,initial,appearance,
                         scale=policy.distance_scale_m)
        np.savez_compressed(out/(name+'.npz'), **values)
        tube = values['scores'] <= q
        unsafe = values['outcomes'] == 'unsafe'
        exits = values['outcomes'] == 'out_of_domain'
        row = dict(n=n, q_m=q, in_tube=int(tube.sum()), unsafe=int(unsafe.sum()),
                   unsafe_in_tube=int((tube & unsafe).sum()), exits=int(exits.sum()),
                   success=int((values['outcomes'] == 'success').sum()),
                   mean_capped_time_s=float(values['time_to_goal_capped_seconds'].mean()),
                   empirical_safety_upper_95=1-lower_bound(int(unsafe.sum()),n),
                   accepts_audited_scope_count=int((tube & ~exits).sum()))
        if name == 'ours':
            if row['unsafe_in_tube']:
                raise ValueError('unsafe episode in formally checked error tube')
            row['certified_safety_lower_95']=lower_bound(row['accepts_audited_scope_count'],n)
            row['certified_safety_lower_joint_95']=lower_bound(row['accepts_audited_scope_count'],n,.025)
        else:
            row['empirical_safety_upper_joint_95']=1-lower_bound(int(unsafe.sum()),n,.025)
        report[name] = row
        print(name,row,flush=True)
    write_json(out/'summary.json',report)


def run(out, device):
    out.mkdir(parents=True, exist_ok=False)
    gen, head, arms, scale, domain, hashes, adapter_error = models(device)
    rng = np.random.default_rng(SEED)
    initial = rng.uniform([15.,2.5],[16.,3.],(N,2))
    # float64 noise and dynamics, float32 checkpoint semantics.
    standard = rng.uniform(-1,1,(STEPS,N,2))
    write_json(out / 'protocol.json', dict(
        n=N, horizon=STEPS, seed=SEED, dt=.05, swept_factors=FACTORS, domain=domain.tolist(),
        primary='shared original cGAN z=0 and state head from source 400-image model, frozen actor only',
        source_scale_m=scale, original_noise='independent uniform per coordinate, added AFTER nominal velocity clipping',
        event='upstream closed unsafe rectangle, stop on first observed hit or domain exit',
        clipped_sensitivity='clip both coordinates back to declared model after noise, before safety test',
        checkpoints=hashes, native_adapter_max_difference=adapter_error, code=sha(Path(__file__))))
    rows = {}
    for factor in FACTORS:
        noise = standard * (domain[1]-domain[0]) * factor
        for clipped in (False, True):
            law = ('clipped' if clipped else 'source') + f'_{round(factor*100):02d}'
            rows[law] = {}
            for name, actor in arms.items():
                run_data = simulate(gen, head, actor, scale, initial, noise, domain, clipped)
                np.savez_compressed(out/(law+'_'+name+'.npz'),**run_data)
                rows[law][name] = summary(run_data['flags'])
                if clipped:
                    safe = rows[law][name]['inside_and_safe']
                    rows[law][name]['finite_horizon_safety_bounds_confidence_95'] = [
                        lower_bound(safe,N,.025),upper_bound(safe,N,.025)]
                print(law,name,rows[law][name],flush=True)
    write_json(out / 'stochastic_summary.json', rows)
    camera = camera_evidence()
    write_json(out / 'camera_certificate_summary.json', camera)
    print('camera',camera,flush=True)
    width = float(domain[1,0]-domain[0,0])
    proof = {}
    for factor in FACTORS:
        r = width * factor
        length = math.floor(2*width/r) + 1
        proof[str(factor)] = dict(block_steps=length, per_step_probability=.25,
                                  persistent_in_domain_probability=0.)
    write_json(out/'infinite_domain_closure.json',dict(
        claim='Under the unclipped source law, staying in the declared domain indefinitely has probability zero for any controller.',
        proof='As long as in domain v>=0, each d noise <= -r/2 decreases d by >=r/2. A sufficiently long consecutive block forces exit. Independent blocks have positive probability 4^-m and eventually one occurs almost surely.',
        cases=proof, scope='does not assess safety after exit; the source has not assigned a post-exit closed-domain model'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--fresh-camera',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(3)
    if args.fresh_camera:
        fresh_camera(args.output)
    else:
        run(args.output,args.device)
