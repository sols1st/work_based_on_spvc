"""Task transfers of the SPVC and SPVT perception/control interfaces.

The original-task arms are evaluated from their original experiment packages.
These transfers use a physical task teacher and isolate reproducible
adaptations of the two published interfaces, not the upstream certificates.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from Aebs.curve_braking import plant as curve
from cGAN.taxi_models_and_data import AebsMLPGenerator
from .aebs_matched_native import sha
from .lane_matched_native import ConditionalDiscriminator


ARMS = {'aebs': ('spvt',), 'lane': ('spvc',), 'curve': ('spvc', 'spvt')}
# Physical observation normalization and sensor side-channel dimensions.
DIMS = {'aebs': (1, 0, 1, 1), 'lane': (2, 0, 0, 1), 'curve': (3, 1, 3, 2)}
SEED = 202611300421


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def gray(image, size):
    im = Image.fromarray(image) if isinstance(image, np.ndarray) else image
    return np.asarray(im.convert('L').resize(size, Image.Resampling.BICUBIC)).reshape(-1)


def open_gray(path, size):
    with Image.open(path) as image:
        return gray(image, size)


def bank(task, source, method):
    """Read the exact training and development partitions of the matched arms."""
    size = (32, 32) if method == 'spvc' else (16, 8)
    reconstruction = {}
    if task == 'curve':
        file = source / 'static.npz'
        with np.load(file) as data:
            split = data['split']
            state = curve.normalize(data['states'])
            kappa = data['kappas'][:, None] / .02
            images = np.stack([gray(im, size) for im in data['images']])
        values = np.column_stack((state, kappa))
        paths = [file]
    elif task == 'lane':
        from .lane_matched_data import render
        paths = []
        values, images, split = [], [], []
        for part in ('train', 'development'):
            folder = source / 'bank'
            labels = folder / f'{part}.npz'
            paths.append(labels)
            with np.load(labels) as data:
                states = data['states_cm_degrees']
                digests = data['rgb_sha256']
                stored_gray = data['gray']
            values.append(np.column_stack((states[:, 0] / 85, np.deg2rad(states[:, 1]) / .30)))
            cached = folder / f'{part}_rgb.npy'
            if cached.exists():
                paths.append(cached)
                images.append(np.stack([gray(im, size) for im in np.load(cached, mmap_mode='r')]))
            else:
                from .lane_matched_data import grayscale
                converted = []
                mismatches, max_delta = 0, 0
                for first in range(0, len(states), 128):
                    idx = slice(first, first+128)
                    restored = render(states[idx])
                    mismatches += sum(hashlib.sha256(im.tobytes()).hexdigest() != expected
                                      for im, expected in zip(restored, digests[idx]))
                    delta = np.abs(grayscale(restored).astype(np.int16) - stored_gray[idx]).max()
                    max_delta = max(max_delta, int(delta))
                    converted.extend(gray(im, size) for im in restored)
                if max_delta > 1:
                    raise ValueError('local lane reconstruction differs from the shared gray bank by more than one level')
                reconstruction[part] = dict(nonidentical_rgb=mismatches, max_gray16_level_delta=max_delta)
                images.append(np.stack(converted))
            split.extend([part] * len(states))
        values, images, split = np.concatenate(values), np.concatenate(images), np.array(split)
    else:
        paths = [source / 'manifest.npz', source / 'data_protocol.json']
        config = json.loads(paths[1].read_text())
        folder = Path(config['source'])
        with np.load(paths[0]) as data:
            fit = np.isin(data['split'], ['train', 'development'])
            split = data['split'][fit]
            values = data['distance_m'][fit, None] / config['train_distance_scale_m']
            images = np.stack([open_gray(folder / f, size) for f in data['files'][fit]])
    parts = []
    for mask in (split == 'train', np.isin(split, ['val', 'development'])):
        parts.append((torch.tensor(images[mask]).float().div_(127.5).sub_(1),
                      torch.tensor(values[mask], dtype=torch.float32)))
    return parts, paths, reconstruction


def upstream_spvt(path):
    spec = importlib.util.spec_from_file_location('precision_upstream_spvt_model', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build(task, method, upstream):
    obs, context, sensors, actions = DIMS[task]
    if method == 'spvc':
        generator = AebsMLPGenerator(4, obs + context)
        head = nn.Sequential(nn.Linear(1024, 256), nn.LayerNorm(256), nn.ReLU(),
                             nn.Linear(256, 64), nn.LayerNorm(64), nn.ReLU(), nn.Linear(64, obs))
        actor = nn.Sequential(nn.Linear(obs + sensors, 64), nn.Tanh(),
                              nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, actions), nn.Tanh())
        return generator, head, actor
    original = upstream_spvt(upstream)
    return (original.MLPGenerator(state_dim=obs + context), None,
            original.E2ENetworkBN([128 + sensors, 64, 32, 8, actions]))


class Discriminator(ConditionalDiscriminator):
    def __init__(self, state_dim):
        super().__init__()
        from .lane_matched_native import spectral_layer
        self.net[0] = spectral_layer(nn.Conv2d(1 + state_dim, 32, 3, stride=2, padding=1))

    def forward(self, gray, state):
        labels = state[:, :, None, None].expand(-1, -1, 8, 16)
        return self.net(torch.cat((gray.reshape(-1, 1, 8, 16), labels), dim=1))


def interval(layers, lower, upper):
    for layer in layers:
        if isinstance(layer, nn.Linear):
            mid, rad = (upper + lower) * .5, (upper - lower) * .5
            mid, rad = layer(mid), F.linear(rad, layer.weight.abs())
            lower, upper = mid - rad, mid + rad
        elif isinstance(layer, nn.BatchNorm1d):
            if layer.training:
                raise ValueError('interval BatchNorm requires fixed running statistics')
            scale = layer.weight / (layer.running_var + layer.eps).sqrt()
            offset = layer.bias - scale * layer.running_mean
            end1, end2 = lower * scale + offset, upper * scale + offset
            lower, upper = torch.minimum(end1, end2), torch.maximum(end1, end2)
        elif isinstance(layer, (nn.ReLU, nn.Tanh)):
            # In-place ReLU in the upstream generator cannot modify band inputs.
            fn = torch.relu if isinstance(layer, nn.ReLU) else torch.tanh
            lower, upper = fn(lower), fn(upper)
        else:
            raise TypeError(type(layer))
    return lower, upper


def task_targets(task, x, labels, teacher, distance_scale):
    """Nominal expert, shared task units and truthful nonvisual sensor inputs."""
    repeats = 1 if task == 'lane' else 4
    x, labels = x.repeat_interleave(repeats, dim=0), labels.repeat_interleave(repeats, dim=0)
    if task == 'lane':
        sensor = labels[:, :0]
        physical = torch.stack((labels[:, 0] * 85, torch.rad2deg(labels[:, 1] * .30)), 1)
        from .lane_matched_native import pid_target
        target = pid_target(physical)
    elif task == 'aebs':
        speed = torch.linspace(.1, 3, repeats, device=x.device).repeat(len(labels) // repeats)[:, None]
        sensor = speed / 3
        with torch.no_grad():
            target = teacher.forward_observation(labels[:, :1], speed).clamp(-3, 3) / 3
    else:
        v = torch.linspace(.08, 2.45, repeats, device=x.device).repeat(len(labels) // repeats)
        angle = (2 * torch.rand_like(v) - 1) * .07
        e, psi, d = labels[:, 0] * .65, labels[:, 1] * .19, 4 + 2 * labels[:, 2]
        k = labels[:, 3] * .02
        sensor = torch.stack((v / 2.6, angle / .07, labels[:, 3]), 1)
        brake = -(v.square() / (2 * (d - 4).clamp_min(.10))).clamp(1.20, 3.5) / 3.5
        turn = ((torch.atan(2.6 * (k - .65 * e - 1.1 * psi)) - angle) * 1.25).clamp(-.16, .16) / .16
        target = torch.stack((brake, turn), 1)
    return x, labels, sensor, target


def fit(task, method, source, out, upstream, device):
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(SEED)
    (train, dev), data_files, reconstruction = bank(task, source, method)
    images, x = [t.to(device) for t in train]
    dev_images, dev_x = [t.to(device) for t in dev]
    gen, head, actor = build(task, method, upstream)
    gen, actor = gen.to(device), actor.to(device)
    obs = DIMS[task][0]
    is_spvc = method == 'spvc'
    if is_spvc:
        head = head.to(device)
    teacher, teacher_path = None, None
    if task == 'aebs':
        from .aebs_matched_robust import fresh_policy
        teacher_path = source / 'upstream/Aebs/controller/best_model/best_model.zip'
        scale = json.loads((source / 'data_protocol.json').read_text())['train_distance_scale_m']
        teacher = fresh_policy(teacher_path, scale).to(device)
    else:
        scale = None
    noise_dim = 4 if is_spvc else 10
    def noise(n):
        shape = (n, noise_dim)
        return torch.randn(shape, device=device) if is_spvc else torch.rand(shape, device=device) * 2 - 1

    opt = torch.optim.Adam(gen.parameters(), lr=.0003 if is_spvc else .0007)
    if not is_spvc:
        dis = Discriminator(x.shape[1]).to(device)
        dis_opt = torch.optim.Adam(dis.parameters(), lr=.0007, betas=(.5, .999))
    gen_epochs = 120 if is_spvc else 60
    # Development checks use the same objective as fitting the generator.
    best, generator_state = float('inf'), None
    for epoch in range(gen_epochs):
        for ids in torch.randperm(len(x), device=device).split(256):
            pred = gen(noise(len(ids)), x[ids]).flatten(1)
            if is_spvc:
                loss = (pred - images[ids]).square().mean()
            else:
                real_loss = F.relu(1 - dis(images[ids], x[ids])).mean()
                fake_loss = F.relu(1 + dis(pred.detach(), x[ids])).mean()
                dis_opt.zero_grad(set_to_none=True)
                (real_loss + fake_loss).backward()
                dis_opt.step()
                loss = -dis(pred, x[ids]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            if is_spvc:
                z = dev_x.new_zeros(len(dev_x), noise_dim)
                score = float((gen(z, dev_x).flatten(1) - dev_images).square().mean())
                if score < best:
                    best, generator_state = score, copy.deepcopy(gen.state_dict())
        if (epoch + 1) % 20 == 0:
            print(task, method, 'generator', epoch + 1, float(loss.detach()), flush=True)
    if is_spvc:
        gen.load_state_dict(generator_state)
    gen.eval().requires_grad_(False)

    if is_spvc:
        opt = torch.optim.Adam(head.parameters(), lr=.0005)
        for _ in range(60):
            for ids in torch.randperm(len(x), device=device).split(256):
                with torch.no_grad():
                    generated = gen(noise(len(ids)), x[ids]).flatten(1)
                loss = F.mse_loss(head(generated), x[ids, :obs])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        head.eval().requires_grad_(False)

    # Choose the controller on ground-truth task expert predictions from the
    # disjoint development images; do not select on closed-loop test trajectories.
    dev_images, dev_x, dev_sensors, dev_targets = task_targets(task, dev_images, dev_x, teacher, scale)
    if is_spvc:
        dev_inputs = torch.cat((head(dev_images), dev_sensors), dim=1)
    else:
        dev_inputs = torch.cat((dev_images, dev_sensors), dim=1)
    opt = torch.optim.Adam(actor.parameters(), lr=.0007)
    best, best_state, selected_epoch = float('inf'), None, None
    for epoch in range(90):
        actor.train()
        for ids in torch.randperm(len(x), device=device).split(256):
            if len(ids) < 2:
                continue
            batch, labels, sensors, target = task_targets(task, images[ids], x[ids], teacher, scale)
            if is_spvc:
                nominal = actor(torch.cat((labels[:, :obs], sensors), dim=1))
                estimates = head(gen(noise(len(labels)), labels).flatten(1))
                generated_action = actor(torch.cat((estimates, sensors), dim=1))
                loss = F.mse_loss(nominal, target) + .25 * F.mse_loss(generated_action, target)
            else:
                loss = F.mse_loss(actor(torch.cat((batch, sensors), dim=1)), target)
                if epoch >= 45:
                    latent = labels.new_full((len(labels), noise_dim), .8)
                    lows, highs = interval(gen.model, torch.cat((-latent, labels), dim=1),
                                            torch.cat((latent, labels), dim=1))
                    actor.eval()
                    low, high = interval(actor.network, torch.cat((lows, sensors), dim=1),
                                         torch.cat((highs, sensors), dim=1))
                    loss = loss + .10 * (high - low).abs().mean()
                    actor.train()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if is_spvc or epoch >= 45:
            actor.eval()
            with torch.no_grad():
                score = float(F.mse_loss(actor(dev_inputs), dev_targets))
            if score < best:
                best, best_state, selected_epoch = score, copy.deepcopy(actor.state_dict()), epoch + 1
        if (epoch + 1) % 15 == 0:
            print(task, method, 'controller', epoch + 1, best, flush=True)
    actor.load_state_dict(best_state)
    torch.save(dict(task=task, method=method, actor=actor.cpu().state_dict(),
                    generator=gen.cpu().state_dict(), head=head.cpu().state_dict() if is_spvc else None),
               out / 'model.pt')
    write(out / 'training.json', dict(task=task, method=method, seed=SEED, train=len(train[0]),
          development=len(dev[0]), generator_epochs=gen_epochs, controller_epochs=90,
          selected_epoch=selected_epoch, development_action_mse=best,
          gray_shape=[32, 32] if is_spvc else [8, 16],
          generator_loss='pixel MSE' if is_spvc else 'conditional hinge GAN',
          head_epochs=60 if is_spvc else 0,
          control_loss=('state teacher with generated-observation expected imitation penalty' if is_spvc
                        else 'image teacher and final 45 epochs learning with generated action IBP gap'),
          teacher={'aebs':'same initial PPO', 'lane':'same PID', 'curve':'same physical expert'}[task],
          sources={str(p):sha(p) for p in data_files + ([teacher_path] if teacher_path else [])},
          lane_bank_reconstruction=reconstruction,
          model_sha256=sha(out / 'model.pt'), upstream_spvt_model_sha256=sha(upstream),
          scope='task-adapted interface comparison; no source edits or transferred safety certificate'))


def load(task, method, out, upstream):
    _, head, actor = build(task, method, upstream)
    state = torch.load(out / 'model.pt', map_location='cpu', weights_only=True)
    if (task, method) != (state['task'], state['method']):
        raise ValueError('checkpoint does not match task and method')
    actor.load_state_dict(state['actor'])
    if head is not None:
        head.load_state_dict(state['head'])
        head.eval().requires_grad_(False)
    return head, actor.eval().requires_grad_(False)


def parking_head():
    return nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 64),
                         nn.GELU(), nn.Linear(64, 1))


def fit_parking(source, out, device):
    """An explicit measurement adapter for the common low-speed module only."""
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(SEED)
    (train, dev), files, _ = bank('aebs', source, 'spvt')
    x, y = [t.to(device) for t in train]
    xd, yd = [t.to(device) for t in dev]
    model = parking_head().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    best, checkpoint, selected = float('inf'), None, None
    for ep in range(65):
        for ids in torch.randperm(len(x), device=device).split(256):
            loss = (model(x[ids]) - y[ids]).abs().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            dev_loss = float((model(xd) - yd).abs().mean())
        if dev_loss < best:
            best, checkpoint, selected = dev_loss, copy.deepcopy(model.state_dict()), ep + 1
    model.load_state_dict(checkpoint)
    torch.save(model.cpu().state_dict(), out/'parking_head.pt')
    write(out/'training.json', dict(seed=SEED, train=len(x), development=len(xd), epochs=65,
          selected_epoch=selected, development_mae_normalized=best,
          sources={str(p):sha(p) for p in files}, weights=sha(out/'parking_head.pt')))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('task', choices=ARMS)
    p.add_argument('method', choices=('spvc', 'spvt', 'spvt_parking'))
    p.add_argument('source', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--upstream', type=Path, default=Path('../external/SPVT/model/model.py'))
    p.add_argument('--device', default='cpu')
    p.add_argument('--threads', type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    if (a.task, a.method) == ('aebs', 'spvt_parking'):
        fit_parking(a.source, a.output, a.device)
    elif a.method in ARMS[a.task]:
        fit(a.task, a.method, a.source, a.output, a.upstream, a.device)
    else:
        p.error('use the already trained native arm in its original task')
