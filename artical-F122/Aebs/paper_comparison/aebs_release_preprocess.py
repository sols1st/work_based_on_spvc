"""Matched AEBS replay using SPVC's published pixel preprocessing at both endpoints."""
import argparse
from functools import partial
import ast
import hashlib
import json
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from .aebs_matched_data import write_json

MATCHED = Path('results/aebs_matched_complete_20261125')
FRESH = Path('results/paper_claims_matched_r1/fresh_camera')
OUT = Path('results/aebs_release_preprocess_20261208')
UP = OUT / 'upstream'
H5 = Path('Aebs/data/Downsampled.h5')
PPO = Path('Aebs/controller/best_model/best_model.zip')
GEN = Path('Aebs/cGAN/mlp_supervised_ld4/mlp_supervised.pth')
HEAD = Path('Aebs/controller/state_net_trained.pth')
PRE = Path('Aebs/connect/downSample.py')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def init_reader(script):
    # Load the released constants and function verbatim, without running its CSV export.
    global process_image
    tree = ast.parse(script.read_text())
    names = {'stride', 'numPix', 'height', 'width'}
    tree.body = [n for n in tree.body
                 if (isinstance(n, ast.FunctionDef) and n.name == 'computeTrainingImage')
                 or (isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                     and n.targets[0].id in names)]
    namespace = dict(np=np, Image=Image)
    exec(compile(tree, str(script), 'exec'), namespace)
    process_image = namespace['computeTrainingImage']


def read_image(path):
    with Image.open(path) as im:
        rgb = im.convert('RGB')
        return hashlib.sha256(rgb.tobytes()).hexdigest(), process_image(rgb)


def prepare():
    OUT.mkdir(exist_ok=False)
    original = MATCHED / 'upstream'
    protocol = read(MATCHED / 'data_protocol.json')
    archived = read(MATCHED / 'generator_run.json')['source_hashes']
    assert all(sha(original / p) == h for p, h in archived.items())
    previous = read(MATCHED / 'evaluation/evaluation_protocol.json')['sources']
    assert sha(MATCHED / 'manifest.npz') == previous[str(MATCHED / 'manifest.npz')]
    assert sha(original / PPO) == previous[str(original / PPO)]
    source = Path(protocol['source'])
    assert sha(source / 'samples.jsonl') == protocol['samples_sha256']
    shutil.copytree(original, UP)
    write_json(OUT / 'protocol.json', dict(
        release=read(MATCHED / 'generator_run.json')['release'], seed=251, rounds=101,
        generator_epochs=500, head_epochs=50, synthesis_time_argument_seconds=3600,
        selection=read(MATCHED / 'synthesis.json')['selection_rule'],
        evaluation='clean camera; all 7212 holdout images; replay both archived 2000 and 5000 initial and appearance arrays',
        training='published generator and state head initialized from scratch; same frozen state-only PPO initialization',
        ppo_sha256=sha(UP / PPO), preprocess_sha256=sha(UP / PRE), split_sha256=sha(MATCHED / 'manifest.npz'),
        data=protocol, evaluation_outcomes='unchanged matched stopped AEBS protocol'))
    data = np.load(MATCHED / 'manifest.npz')
    images = np.empty((len(data['files']), 32, 32), dtype=np.float32)
    filenames = data['files']
    checksums = data['rgb_sha256']
    with ProcessPoolExecutor(max_workers=16, initializer=init_reader, initargs=(UP / PRE,)) as pool:
        for i, (digest, image) in enumerate(pool.map(read_image, (source / s for s in filenames), chunksize=32)):
            if digest != checksums[i]:
                raise ValueError(str(filenames[i]))
            images[i] = image
    train = data['split'] == 'train'
    hold = data['split'] == 'holdout'
    assert train.sum() == 14388 and hold.sum() == 7212 and len(images) == 24000
    assert images.min() >= 0 and images.max() <= 1
    with h5py.File(UP / H5, 'w') as h5, h5py.File(original / H5) as old:
        labels = data['distance_m'][train].astype('float32')[:, None]
        np.testing.assert_array_equal(labels, old['y_train'][:])
        h5['X_train'] = images[train]
        h5['y_train'] = labels
    np.save(OUT / 'holdout_pixels.npy', images[hold])
    fit = {v.tobytes() for v in images[~hold]}
    write_json(OUT / 'preparation.json', dict(rgb_hashes_checked=len(images), training_rows=int(train.sum()),
               holdout_rows=int(hold.sum()), shared_holdout_pixels=sum(v.tobytes() in fit for v in images[hold]),
               train_h5_sha256=sha(UP / H5), holdout_pixels_sha256=sha(OUT / 'holdout_pixels.npy')))


def shifted_pixels(path, condition):
    from .aebs_matched_rgb import transform_image
    with Image.open(path) as im:
        return process_image(transform_image(im.convert('RGB'), condition))


def prepare_secondary():
    from .aebs_matched_rgb import CONDITIONS
    data = np.load(MATCHED / 'manifest.npz')
    files = data['files'][data['split'] == 'holdout']
    source = Path(read(MATCHED / 'data_protocol.json')['source'])
    write_json(OUT / 'secondary_protocol.json', dict(
        conditions=[name for name, _ in CONDITIONS if name != 'clean'],
        test='archived 2000 paired episodes per condition; evaluation only',
        order='transform full RGB first, then published preprocessing'))
    with ProcessPoolExecutor(max_workers=12, initializer=init_reader, initargs=(UP / PRE,)) as pool:
        for name, _ in CONDITIONS[1:]:
            pixels = list(pool.map(partial(shifted_pixels, condition=name),
                                   (source / path for path in files), chunksize=32))
            np.save(OUT / ('holdout_' + name + '.npy'), np.stack(pixels))
            print('prepared', name, flush=True)


def checkpoint_components(folder, scale):
    from .aebs_matched_evaluate import native_components
    selection = read(folder / 'synthesis.json')
    ckpt = folder / selection['selected']
    assert sha(ckpt) == selection['weights_sha256']
    root = folder / 'upstream'
    return native_components(scale, root / PPO, ckpt, root / HEAD, root / GEN)


def verify_native():
    selection = read(OUT / 'synthesis.json')
    audit_dir = OUT / 'audit'
    audit_dir.mkdir(exist_ok=True)
    best = selection['selected_iteration'] if selection['scored'] else None
    write_json(audit_dir / 'summary.json', dict(best=best))
    if best:
        shutil.copyfile(OUT / selection['selected'], audit_dir / 'best.pt')
    audit_path = audit_dir / 'drift_audit_domain.json'
    if not audit_path.exists():
        subprocess.run([sys.executable, 'Aebs/experiments/audit_upstream_native_drift.py',
                        str(UP), str(audit_dir), '--full-domain'], check=True)
    audit = read(audit_path)
    if best:
        assert audit['weights_sha256'] == selection['weights_sha256']
    return dict(synthesis=selection, audit=audit)


def outcomes(dataset):
    labels, counts = np.unique(dataset['outcomes'], return_counts=True)
    return dict(zip(labels.tolist(), counts.tolist()))


def evaluate():
    import torch
    from Aebs.experiments.native_spvc_camera_cross import robust_policy
    from .aebs_intuitive_evaluate import collect
    from .aebs_matched_rgb import CONDITIONS
    from .aebs_matched_robust import library, scenario
    torch.set_num_threads(2)
    protocol = read(OUT / 'protocol.json')
    assert sha(UP / PPO) == protocol['ppo_sha256'] and sha(UP / PRE) == protocol['preprocess_sha256']
    assert sha(MATCHED / 'manifest.npz') == protocol['split_sha256']
    prep = read(OUT / 'preparation.json')
    scale = protocol['data']['train_distance_scale_m']
    for stage in ('generator', 'state', 'synthesis'):
        log = read(OUT / (stage + '_run.json'))
        assert log['seed'] == 251 and log['h5_sha256'] == prep['train_h5_sha256']
        assert log['source_hashes'] == read(MATCHED / (stage + '_run.json'))['source_hashes']
    assert sha(OUT / 'holdout_pixels.npy') == prep['holdout_pixels_sha256']
    m = np.load(MATCHED / 'manifest.npz')
    bank = library(m, m['split'] == 'holdout')
    native, _, head, gap = checkpoint_components(OUT, scale)
    old, _, _, old_gap = checkpoint_components(MATCHED, scale)
    package = MATCHED / 'own_synthesis/package'
    actor_digest = sha(package / 'policy.pt')
    ours = robust_policy(torch.load(package / 'policy.pt', map_location='cpu'), scale).eval()
    cert = read(FRESH / 'interval_audit.json')
    assert cert['source_policy_sha256'] == actor_digest
    old_eval = MATCHED / 'evaluation'
    sources = read(old_eval / 'evaluation_protocol.json')['sources']
    assert sha(package / 'observation.pt') == sources[str(package / 'observation.pt')]
    actors = {'published_spvc': native, 'bicubic_spvc': old, 'rgb_dino': ours}
    report = dict(static={}, deployment={}, spvc_certificate=verify_native(),
                  model_files_sha256={str(path): sha(path) for path in
                                      (UP / GEN, UP / HEAD, UP / PPO, Path(__file__))},
                  actor_adapter_max_difference=[gap, old_gap], rgb_checkpoint_sha256=actor_digest,
                  rgb_certificate={k:cert[k] for k in ('source_policy_sha256','source_sbc_sha256',
                    'envelope_radius_at_10m','continuous_state_numerical_interval_pass',
                    'actual_witnesses','unresolved_cells','floating_point_formal_proof')})
    for name, _ in CONDITIONS:
        prior = np.load(old_eval / (name + '_static.npz'))
        for key in bank:
            np.testing.assert_array_equal(bank[key], prior[key])
        path = OUT / ('holdout_pixels.npy' if name == 'clean' else 'holdout_' + name + '.npy')
        with torch.inference_mode():
            pixels = torch.from_numpy(np.load(path)).flatten(1)
            distance = torch.cat([head(batch * 2 - 1).flatten() for batch in pixels.split(128)]).numpy() * scale
        predictions = dict(published_spvc=distance, bicubic_spvc=prior['spvc'], rgb_dino=prior['ours'])
        np.savez_compressed(OUT / (name + '_static.npz'), **bank, **predictions)
        report['static'][name] = {}
        for method, values in predictions.items():
            error = np.abs(values - bank['distance_m']) * 100
            report['static'][name][method] = dict(mae_cm=float(error.mean()), p95_cm=float(np.quantile(error, .95)))
        for n in ([2000, 5000] if name == 'clean' else [2000]):
            key = name + '_' + str(n)
            report['deployment'][key] = {}
            archives = {arm: (FRESH / (arm + '.npz') if n == 5000 else
                              old_eval / (name + '__' + arm + '__test.npz'))
                        for arm in ('ours', 'spvc')}
            with np.load(archives['spvc']) as panel:
                initial, appearance = panel['initial'], panel['appearance']
            assert len(initial) == n
            initial_check, appearance_check = scenario(n, 202611300512 if n == 5000 else 2026112504)
            np.testing.assert_array_equal(initial, initial_check)
            np.testing.assert_array_equal(appearance, appearance_check)
            for method, actor in actors.items():
                result = collect(actor, bank, predictions[method] / scale, initial, appearance, scale=scale)
                if method != 'published_spvc':
                    with np.load(archives['ours' if method == 'rgb_dino' else 'spvc']) as control:
                        for field in ('initial', 'appearance', 'outcomes', 'steps'):
                            np.testing.assert_array_equal(result[field], control[field])
                else:
                    np.savez_compressed(OUT / (key + '_episodes.npz'), **result)
                report['deployment'][key][method] = outcomes(result)
        print('evaluated', name, flush=True)
    write_json(OUT / 'comparison.json', report)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('prepare','secondary','evaluate'), default='prepare', nargs='?')
    {'prepare': prepare, 'secondary': prepare_secondary, 'evaluate': evaluate}[cli.parse_args().stage]()
