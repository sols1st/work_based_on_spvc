"""Matched grayscale source ablation; leaves the original SPVC implementation intact."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from Combined_network.model import SubNet
from cGAN.taxi_models_and_data import AebsMLPGenerator
from .aebs_matched_rgb import CONDITIONS, transform_image


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read_gray(source, files, condition, workers):
    def load(name):
        with Image.open(source / name) as raw:
            frame = transform_image(raw.convert('RGB'), condition)
            return np.array(frame.convert('L').resize((32, 32), Image.Resampling.BICUBIC)).reshape(-1)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return torch.from_numpy(np.stack(list(pool.map(load, files))))


def report_error(pred, target):
    err = pred - target
    return dict(n=len(err), mae_cm=float(abs(err).mean()*100), p95_cm=float(np.quantile(abs(err), .95)*100),
                signed_mean_cm=float(err.mean()*100))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('experiment', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--device', default='cuda')
    p.add_argument('--epochs', default=30, type=int)
    p.add_argument('--workers', default=12, type=int)
    p.add_argument('--all-conditions', action='store_true')
    p.add_argument('--recover-summary', action='store_true', help='Read already saved predictions and checkpoints after an interrupted summary write')
    a = p.parse_args()
    torch.set_num_threads(4)
    source_meta = a.experiment / 'data_protocol.json'
    manifest = a.experiment / 'manifest.npz'
    meta = json.loads(source_meta.read_text())
    data = np.load(manifest)
    source = Path(meta['source'])
    dest = a.output
    if not a.recover_summary:
        dest.mkdir(parents=True, exist_ok=False)
    files, splits, distance = data['files'], data['split'], data['distance_m']
    scale = meta['train_distance_scale_m']
    if a.recover_summary:
        preds = np.load(dest/'predictions.npz'); keep = splits=='holdout'
        np.testing.assert_array_equal(preds['files'],files[keep]); np.testing.assert_array_equal(preds['distance_m'],distance[keep])
        arm_names=('generated_gray','camera_gray','published_recipe_retrain')
        source_files=dict(manifest=manifest,generator=a.experiment/'upstream/Aebs/cGAN/mlp_supervised_ld4/mlp_supervised.pth',
                          native_head=a.experiment/'upstream/Aebs/controller/state_net_trained.pth')
        result=dict(seed=251,epochs=a.epochs,batch=128,lr=.0001,device=str(a.device),torch=torch.__version__,
                    counts={k:int((splits==k).sum()) for k in ('train','development','holdout')},
                    source_sha256={k:digest(v) for k,v in source_files.items()},
                    checkpoint_sha256={k:digest(dest/f'{k}.pt') for k in arm_names[:2]},
                    recovery='Predictions and trained checkpoints were already saved; recovered summary from those bytes. Per-epoch selection history was not serialized.',
                    arms={arm:dict(conditions={c:report_error(preds[f'{arm}__{c}'],distance[keep]) for c,_ in CONDITIONS if f'{arm}__{c}' in preds}) for arm in arm_names})
        with (dest/'summary.json').open('x') as f:
            f.write(json.dumps(result,indent=2)+'\n')
        return
    clean = read_gray(source, files, 'clean', a.workers)
    print('read source frames', len(clean), flush=True)
    train, dev, test = [np.flatnonzero(splits == name) for name in ('train','development','holdout')]
    device = torch.device(a.device)
    train_x = clean[train].to(device)
    dev_x = clean[dev].to(device).float() * (2/255) - 1
    target = torch.tensor(distance/scale, device=device, dtype=torch.float32).reshape(-1, 1)
    generator = AebsMLPGenerator(4, 1).to(device)
    genfile = a.experiment/'upstream/Aebs/cGAN/mlp_supervised_ld4/mlp_supervised.pth'
    nativefile = a.experiment/'upstream/Aebs/controller/state_net_trained.pth'
    generator.load_state_dict(torch.load(genfile, weights_only=True, map_location=device))
    generator.eval().requires_grad_(False)
    rows = {}
    models = {}
    start = time.monotonic()
    for arm in ['generated_gray', 'camera_gray']:
        torch.manual_seed(251)
        model = SubNet([1024,256,64,1]).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        order = torch.Generator().manual_seed(911)
        zgen = torch.Generator(device=device).manual_seed(912)
        pgen = torch.Generator(device=device).manual_seed(913)
        best = (float('inf'), -1, None)
        history = []
        train_y, dev_y = target[train], target[dev]
        for epoch in range(1, a.epochs+1):
            model.train()
            for ids in torch.randperm(len(train), generator=order).split(128):
                ids = ids.to(device)
                y = train_y[ids]
                if arm == 'generated_gray':
                    z = torch.rand((len(ids),4), device=device, generator=zgen)*2-1
                    x = generator(z,y).flatten(1)
                else:
                    x = train_x[ids].float()*(2/255)-1
                lip = torch.ones((), device=device)
                for layer in model.modules():
                    if isinstance(layer,torch.nn.Linear):
                        w = layer.weight
                        u = torch.randn((w.shape[0],1),device=device,generator=pgen)
                        v = F.normalize(w.T @ u,dim=0,eps=1e-12)
                        u = F.normalize(w @ v,dim=0,eps=1e-12)
                        lip = lip * (u.T @ w @ v).squeeze()
                loss = F.mse_loss(model(x),y) + .1*F.relu(lip-2).square()
                opt.zero_grad(); loss.backward(); opt.step()
            model.eval()
            with torch.no_grad():
                mse = float(F.mse_loss(model(dev_x),dev_y))
            history.append(mse)
            if mse < best[0]:
                best = (mse,epoch,{k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
            if epoch % 5 == 0:
                print(arm, epoch, mse, flush=True)
        model.load_state_dict(best[2]); models[arm] = model.eval()
        torch.save(best[2],dest/f'{arm}.pt')
        rows[arm] = dict(dev_best_epoch=best[1], dev_normalized_mse=history, conditions={})
    (dest/'fit_history.json').write_text(json.dumps(rows,indent=2)+'\n')
    native = SubNet([1024,256,64,1]).to(device)
    native.load_state_dict(torch.load(nativefile, weights_only=True, map_location=device))
    models['published_recipe_retrain'] = native.eval()
    rows['published_recipe_retrain'] = dict(conditions={})
    predictions = dict(files=files[test],distance_m=distance[test])
    for condition,_ in CONDITIONS if a.all_conditions else CONDITIONS[:1]:
        gray = clean[test] if condition == 'clean' else read_gray(source, files[test],condition,a.workers)
        for arm,model in models.items():
            with torch.inference_mode():
                pred = torch.cat([model(x.to(device).float()*(2/255)-1).cpu().flatten() for x in gray.split(512)]).numpy()*scale
            rows[arm]['conditions'][condition] = report_error(pred,distance[test])
            predictions[f'{arm}__{condition}'] = pred
        print('evaluated',condition,flush=True)
    np.savez_compressed(dest/'predictions.npz',**predictions)
    info = dict(seed=251, epochs=a.epochs,batch=128,lr=.0001,device=str(device),torch=torch.__version__,
                counts=dict(train=len(train),development=len(dev),holdout=len(test)),source=str(source),
                manifest_sha256=digest(manifest),generator_sha256=digest(genfile),native_head_sha256=digest(nativefile),
                duration_after_image_cache_s=time.monotonic()-start, arms=rows)
    (dest/'summary.json').write_text(json.dumps(info,indent=2)+'\n')


if __name__ == '__main__':
    main()
