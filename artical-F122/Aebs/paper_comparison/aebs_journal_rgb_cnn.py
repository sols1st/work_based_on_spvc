"""Train a lightweight RGB distance frontend from scratch on the common AEBS split."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

from .aebs_matched_data import write_json
from .aebs_matched_evaluate import read, sha


class Images(Dataset):
    def __init__(self, base, files):
        self.base, self.files = base, files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        with Image.open(self.base/self.files[index]) as image:
            # Starts from the same RGB source and 224-pixel rasterization.
            rgb = image.convert('RGB').resize((224,224), Image.Resampling.BICUBIC)
            rgb = rgb.resize((112,112), Image.Resampling.BOX)
        return torch.from_numpy(np.array(rgb)).permute(2,0,1)


def predict(model, images, device):
    with torch.no_grad():
        return torch.cat([model(chunk.to(device).float()/255.).flatten().cpu()
                          for chunk in images.split(128)])


def run(source, output, device):
    output.mkdir(exist_ok=False)
    manifest = dict(np.load(source/'manifest.npz'))
    protocol = read(source/'data_protocol.json')
    scale = protocol['train_distance_scale_m']
    model = nn.Sequential(
        nn.Conv2d(3,16,5,stride=2,padding=2),nn.BatchNorm2d(16),nn.GELU(),
        nn.Conv2d(16,32,3,stride=2,padding=1),nn.BatchNorm2d(32),nn.GELU(),
        nn.Conv2d(32,48,3,stride=2,padding=1),nn.BatchNorm2d(48),nn.GELU(),
        nn.AdaptiveAvgPool2d((4,4)),nn.Flatten(),nn.Linear(768,64),nn.GELU(),nn.Linear(64,1)).to(device)
    images, target = {}, {}
    for split in ('train','development','holdout'):
        mask = manifest['split']==split
        images[split] = torch.cat(list(DataLoader(Images(Path(protocol['source']),manifest['files'][mask]),
                                  batch_size=128,num_workers=8,multiprocessing_context='spawn')))
        target[split] = torch.from_numpy(manifest['distance_m'][mask]).float()/scale
        print(split,len(target[split]),flush=True)
    opt = torch.optim.AdamW(model.parameters(),lr=.001)
    batches = DataLoader(TensorDataset(images['train'],target['train']),batch_size=128,shuffle=True)
    history = []
    best = float('inf')
    for epoch in range(20):
        model.train()
        for x,y in batches:
            loss = (model(x.to(device).float()/255.).flatten()-y.to(device)).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        dev = predict(model,images['development'],device)-target['development']
        mse = float(dev.square().mean())
        history.append(dict(epoch=epoch+1,dev_mse=mse,dev_mae_m=float(dev.abs().mean())*scale))
        if mse < best:
            best = mse
            torch.save(model.state_dict(),output/'model.pt')
        print(history[-1],flush=True)
    model.load_state_dict(torch.load(output/'model.pt',map_location=device,weights_only=True))
    predicted = predict(model,images['holdout'],device).numpy()*scale
    keep = manifest['split']=='holdout'
    e = np.abs(predicted-manifest['distance_m'][keep])
    np.savez_compressed(output/'holdout.npz',cnn_m=predicted,files=manifest['files'][keep],distance_m=manifest['distance_m'][keep])
    write_json(output/'summary.json',dict(n=len(e),mae_m=float(e.mean()),p95_m=float(np.quantile(e,.95)),
        architecture='RGB224, fixed box pooling to 112, 3 strided convolutions, 4x4 pool, 64 and 1 output',
        parameters=sum(p.numel() for p in model.parameters()),seed=2026112976,epochs=20,history=history,
        data_manifest_sha256=sha(source/'manifest.npz'),model_sha256=sha(output/'model.pt'),device=device))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--device',default='cuda')
    a=p.parse_args()
    torch.manual_seed(2026112976)
    torch.set_num_threads(4)
    run(a.source,a.output,a.device)
