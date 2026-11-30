from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))
from Aebs.paper_comparison import lane_matched_evaluate as evaluation

CALIBRATION_SEED = 2026112701
TEST_SEED = 2026112702

def main():
    experiment = Path(sys.argv[1])
    repair = experiment / 'own_certificate_repair_v1'
    output = Path(sys.argv[2])
    output.mkdir(exist_ok=False)
    before = experiment / 'own'
    after = repair / 'repaired_r3'
    selected = evaluation.read(experiment / 'evaluation_native/native_selection.json')['selected']
    sys.path[:0] = [str((experiment/'native').resolve()), str((experiment/'native/spvt').resolve())]
    from model.model import get_model

    native = get_model()
    assert evaluation.sha(Path(selected['path'])) == selected['sha256']
    native.load_state_dict(torch.load(selected['path'], map_location='cpu', weights_only=False)['model_state_dict'])
    assert evaluation.sha(before/'patch_projection.pt') == evaluation.sha(after/'patch_projection.pt')
    record = dict(calibration_seed=CALIBRATION_SEED, blind_seed=TEST_SEED, calibration_count=199,
                  blind_count=500, initial_box_cm_degrees=[[-60,-7],[60,7]], horizon_steps=160,
                  actor_original=evaluation.sha(before/'actor.pt'), actor_repaired=evaluation.sha(after/'actor.pt'),
                  projection=evaluation.sha(after/'patch_projection.pt'), native_checkpoint=selected['sha256'],
                  barrier=evaluation.sha(repair/'barrier_r8_q20/sbc.pt'))
    evaluation.write_json(output/'protocol.json',record)
    evaluation.CAL_SEED, evaluation.TEST_SEED = CALIBRATION_SEED, TEST_SEED
    torch.set_num_threads(2)
    with ProcessPoolExecutor(12,mp_context=multiprocessing.get_context('spawn')) as pool:
        baseline = evaluation.NativeCamera(native)
        evaluation.run_arm('spvt', baseline, output, pool, 12, 128)
        for name, source in [('own_repaired',after),('own_original',before)]:
            camera = evaluation.OwnCamera(source,'cuda')
            evaluation.run_arm(name,camera,output,pool,12,96)
            del camera
            torch.cuda.empty_cache()
    initial_states = [np.load(output/f'{name}_test.npz')['states'][:,0] for name in ('spvt','own_repaired','own_original')]
    assert all(np.array_equal(initial_states[0], v) for v in initial_states[1:])

if __name__ == '__main__':
    main()
