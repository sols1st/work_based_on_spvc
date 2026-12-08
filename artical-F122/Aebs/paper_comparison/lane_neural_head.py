"""Pure-neural lane readout: frozen DINOv2 patch map -> small conv/MLP head -> (e, psi).

No hand-written lane detection, no camera intrinsics. Supervision is only (RGB, state label)
from the shared 11/25 bank. The bank RGB is re-rendered from the stored states and checked
against the stored per-image SHA-256 before use.

Stages
  features   re-render the bank, verify hashes, cache frozen DINO 16x16x384 patch tokens (fp16)
  train      fit the head with several seeds, select on development MSE only
  static     report development/test MAE and P95 for the selected head and the old ridge head
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from .lane_matched_data import render, write_json
from .lane_matched_native import sha

BANK = Path('results/lane_matched_complete_20261125/bank')
OLD_HEAD = Path('results/lane_matched_complete_20261125/own/patch_projection.pt')
PARTS = ('train', 'development', 'test')
SCALE = (85.0, 0.30)          # same normalisation as the controller input (e/85 cm, psi/0.30 rad)
FORMAT = 'lane_dino_conv_head_v1'


class ConvHead(nn.Module):
    """384x16x16 -> 1x1 conv 64 -> 3x3 conv 32 -> 3x3 stride-2 conv 32 -> MLP 2048-64-2."""

    def __init__(self, width=64, mid=32, hidden=64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(384, width, 1), nn.GELU(),
            nn.Conv2d(width, mid, 3, padding=1), nn.GELU(),
            nn.Conv2d(mid, mid, 3, stride=2, padding=1), nn.GELU())
        self.mlp = nn.Sequential(nn.Flatten(), nn.Linear(mid * 8 * 8, hidden), nn.GELU(), nn.Linear(hidden, 2))

    def forward(self, tokens):
        # tokens: (B, 256, 384) DINO x_norm_patchtokens, row-major 16x16 grid
        x = tokens.transpose(1, 2).reshape(-1, 384, 16, 16)
        return self.mlp(self.conv(x))


def targets(states):
    s = torch.as_tensor(states, dtype=torch.float32)
    return torch.stack([s[:, 0] / SCALE[0], torch.deg2rad(s[:, 1]) / SCALE[1]], 1)


def load_backbone(device):
    from Aebs.dino_latent.backbone import FrozenDinoV2
    from .lane_matched_own import REPO, WEIGHTS
    return FrozenDinoV2(REPO, WEIGHTS, device), WEIGHTS


@torch.inference_mode()
def tokens_of(backbone, rgb, device):
    image = torch.as_tensor(np.asarray(rgb)).to(device).permute(0, 3, 1, 2).float() / 255
    return backbone.backbone.forward_features(backbone.preprocess(image))['x_norm_patchtokens']


def stage_features(out, device):
    out.mkdir(parents=True, exist_ok=True)
    backbone, weights = load_backbone(device)
    manifest = {}
    if True:  # rendering is ~3 ms/image; done in-process
        for part in PARTS:
            path = out / f'{part}_tokens.npy'
            data = np.load(BANK / f'{part}.npz')
            states, digests = data['states_cm_degrees'], data['rgb_sha256']
            store = np.lib.format.open_memmap(path, mode='w+', dtype=np.float16, shape=(len(states), 256, 384))
            start, mismatches = time.monotonic(), 0
            for first in range(0, len(states), 256):
                chunk = states[first:first + 256]
                rgb = render(chunk)
                for i, image in enumerate(rgb):
                    if hashlib.sha256(image.tobytes()).hexdigest() != str(digests[first + i]):
                        mismatches += 1
                for j in range(0, len(rgb), 64):
                    store[first + j:first + j + 64] = tokens_of(backbone, rgb[j:j + 64], device).cpu().numpy().astype(np.float16)
                if first % 2048 == 0:
                    print(part, first, '/', len(states), f'{time.monotonic() - start:.0f}s', flush=True)
            store.flush()
            if mismatches:
                raise RuntimeError(f'{part}: {mismatches} re-rendered images differ from the registered bank')
            manifest[part] = dict(n=len(states), rgb_hash_mismatches=0, seconds=time.monotonic() - start)
    manifest.update(dino_weights_sha256=sha(weights), bank_sha256={p: sha(BANK / f'{p}.npz') for p in PARTS})
    write_json(out / 'features.json', manifest)


def errors_cm_deg(pred, y):
    d = (pred - y).abs()
    return torch.stack([d[:, 0] * SCALE[0], torch.rad2deg(d[:, 1] * SCALE[1])], 1)


@torch.no_grad()
def predict(head, tokens, batch=512):
    head.eval()
    return torch.cat([head(torch.from_numpy(np.asarray(tokens[i:i + batch], dtype=np.float32)))
                      for i in range(0, len(tokens), batch)])


def stage_train(out, seeds, epochs):
    torch.set_num_threads(8)
    train_tok = np.load(out / 'train_tokens.npy', mmap_mode='r')
    dev_tok = np.load(out / 'development_tokens.npy', mmap_mode='r')
    train_y = targets(np.load(BANK / 'train.npz')['states_cm_degrees'])
    dev_y = targets(np.load(BANK / 'development.npz')['states_cm_degrees'])
    train_all = torch.from_numpy(np.asarray(train_tok))   # fp16 in RAM, ~3.9 GB
    runs = []
    for seed in seeds:
        torch.manual_seed(seed)
        head = ConvHead()
        opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
        steps = epochs * math.ceil(len(train_y) / 128)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=.1)
        best, best_state, history = float('inf'), None, []
        start = time.monotonic()
        for epoch in range(1, epochs + 1):
            head.train()
            for ids in torch.randperm(len(train_y)).split(128):
                loss = (head(train_all[ids].float()) - train_y[ids]).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
            dev_mse = float((predict(head, dev_tok) - dev_y).square().mean())
            history.append(dict(epoch=epoch, train_last_batch=float(loss), dev_mse=dev_mse))
            print(dict(seed=seed, epoch=epoch, dev_mse=dev_mse, s=round(time.monotonic() - start)), flush=True)
            if dev_mse < best:
                best, best_state = dev_mse, {k: v.clone() for k, v in head.state_dict().items()}
        torch.save(dict(format=FORMAT, state_dict=best_state, seed=seed), out / f'head_seed{seed}.pt')
        runs.append(dict(seed=seed, best_dev_mse=best, history=history, sha256=sha(out / f'head_seed{seed}.pt')))
    chosen = min(runs, key=lambda r: r['best_dev_mse'])
    (out / 'head.pt').write_bytes((out / f"head_seed{chosen['seed']}.pt").read_bytes())
    write_json(out / 'training.json', dict(
        architecture=str(ConvHead()), parameters=sum(p.numel() for p in ConvHead().parameters()),
        optimiser='AdamW lr 1e-3 one-cycle, wd 1e-4, batch 128, MSE on (e/85cm, psi/0.30rad)',
        epochs=epochs, selection='lowest development MSE over seeds and epochs; test never used',
        runs=runs, chosen_seed=chosen['seed'], head_sha256=sha(out / 'head.pt')))


def stage_static(out):
    torch.set_num_threads(8)
    head = ConvHead()
    head.load_state_dict(torch.load(out / 'head.pt', weights_only=True)['state_dict'])
    old = torch.load(OLD_HEAD, weights_only=True)
    result = {}
    for part in ('development', 'test'):
        tok = np.load(out / f'{part}_tokens.npy', mmap_mode='r')
        states = np.load(BANK / f'{part}.npz')['states_cm_degrees']
        y = targets(states)
        new = predict(head, tok)
        pooled = torch.cat([torch.nn.functional.avg_pool2d(
            torch.from_numpy(np.asarray(tok[i:i + 512], dtype=np.float32)).transpose(1, 2).reshape(-1, 384, 16, 16), 4).flatten(1)
            for i in range(0, len(tok), 512)])
        ridge = ((pooled - old['mean']) / old['std']) @ old['weight'] + old['bias']
        near = torch.from_numpy((abs(states[:, 0]) <= 10) & (abs(states[:, 1]) <= 2))
        rows = {}
        for name, pred in (('old_ridge_4x4', ridge), ('conv_head', new)):
            err = errors_cm_deg(pred, y)
            rows[name] = dict(
                mae_cm_deg=err.mean(0).tolist(), p95_cm_deg=torch.quantile(err, .95, dim=0).tolist(),
                near_center_n=int(near.sum()), near_center_mae_cm_deg=err[near].mean(0).tolist(),
                near_center_p95_cm_deg=torch.quantile(err[near], .95, dim=0).tolist())
        result[part] = rows
    write_json(out / 'static.json', result)
    print(json.dumps(result, indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['features', 'train', 'static'])
    p.add_argument('out', type=Path)
    p.add_argument('--device', default='cpu')
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--epochs', type=int, default=30)
    a = p.parse_args()
    torch.set_num_threads(8)
    if a.stage == 'features':
        stage_features(a.out, a.device)
    elif a.stage == 'train':
        stage_train(a.out, a.seeds, a.epochs)
    else:
        stage_static(a.out)
