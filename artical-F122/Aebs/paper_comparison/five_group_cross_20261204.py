"""New matched 2×2 AEBS crossed readout/policy replays; certificates stay with their own arms."""
import copy
import json
from pathlib import Path
import sys

import numpy as np
import torch

from Aebs.vision_sls.conformal import cp_quantile
from .aebs_intuitive_evaluate import collect, summary
from .aebs_matched_evaluate import native_components, sha
from .aebs_matched_robust import scenario
from .aebs_matched_data import write_json


def main():
    root, dest = map(Path,sys.argv[1:]); dest.mkdir(exist_ok=False)
    torch.set_num_threads(3)
    package = root/'own_synthesis/package'
    upstream=root/'upstream/Aebs'
    paths=dict(ppo=upstream/'controller/best_model/best_model.zip',pair=root/'last_verified.pt',
               front=upstream/'controller/state_net_trained.pth',gen=upstream/'cGAN/mlp_supervised_ld4/mlp_supervised.pth',
               robust=package/'policy.pt',static=root/'evaluation/clean_static.npz')
    registered=json.loads((root/'evaluation/evaluation_protocol.json').read_text())['sources']
    for key in ('ppo','pair','front','gen','robust'):
        assert sha(paths[key]) == registered[str(paths[key])],key
    scale=json.loads((root/'data_protocol.json').read_text())['train_distance_scale_m']
    spvc,ppo,_,match=native_components(scale,paths['ppo'],paths['pair'],paths['front'],paths['gen'])
    robust=copy.deepcopy(ppo)
    robust.load_state_dict(torch.load(paths['robust'],map_location='cpu',weights_only=False)['state_dict'])
    frozen=dict(np.load(paths['static']))
    bank={k:frozen[k] for k in ('distance_m','appearance','files')}
    seeds=dict(calibration=202612040601,test=202612040602)
    sizes=dict(calibration=499,test=2000)
    write_json(dest/'protocol.json',dict(seeds=seeds,sizes=sizes,scale=scale,source_sha256={k:sha(v) for k,v in paths.items()},
        adapter_parity_mps2=match, scope='paired frozen camera-library replay; diagnostic crosses are not original methods or newly certified systems'))
    rows={}
    for front in ('spvc','ours'):
        for name,policy in [('spvc',spvc),('initial_ppo',ppo),('robust',robust)]:
            arm=f'{front}__{name}'
            for phase in ('calibration','test'):
                x,env=scenario(sizes[phase],seeds[phase]); result=collect(policy,bank,frozen[front]/scale,x,env,scale=scale)
                np.savez_compressed(dest/f'{arm}__{phase}.npz',**result)
                if phase=='calibration': q=cp_quantile(result['scores'],.05)
            rows[arm]=summary(result,q['q_hat']); print(arm, rows[arm],flush=True)
    write_json(dest/'summary.json',rows)


if __name__=='__main__':
    main()
