"""Compose the nominal-policy interval audit with the shared terminal approach."""
import argparse
from pathlib import Path
import math

import torch

from Aebs.vision_sls.audit_sbc_cp import region_grid
from Aebs.vision_sls.sbc_cp import load_sbc_checkpoint, monotone_box_bounds
from .aebs_matched_data import write_json
from .aebs_matched_evaluate import read, sha


def certify(source, safety, output):
    base = read(safety/'aebs_journal_base/report.json')
    artifact = source/'own_synthesis/package'
    barrier_dir = source/'evaluation/clean_sbc_repair_v1/barrier_01'
    contract_path = safety/'aebs_journal_stratified_contract.json'
    q = read(contract_path)['calibration']['q_hat']
    assert math.isclose(base['envelope_radius_at_10m'], q, rel_tol=0, abs_tol=1e-12)
    assert base['source_policy_sha256'] == sha(artifact/'policy.pt')
    assert base['source_sbc_sha256'] == sha(barrier_dir/'sbc.pt')
    assert base['source_contract_sha256'] == sha(contract_path)
    cfg = read(barrier_dir/'config.json')
    barrier, _ = load_sbc_checkpoint(barrier_dir/'sbc.pt',cfg)
    barrier = barrier.double().eval().requires_grad_(False)
    scale = torch.tensor([cfg['barrier_distance_scale_m'],1.],dtype=torch.float64)

    def upper(low, high):
        lo,hi = region_grid(low,high,128)
        return float(monotone_box_bounds(barrier,lo.double()/scale,hi.double()/scale)[1].max())

    initial = upper([13.,1.5],[16.,3.])
    reentry = upper([6.8-q,0.],[6.8+q,.35])
    # The base audit checks nonincrease on B < 20. The enlarged initial
    # domain and parking reentry need only fit a strict sublevel of 20.
    level = 16.
    # The base policy is used only with B <= level above 6 m. Return from the
    # parking branch is possible only when d > 6.8-q, with speed <= .35.
    # Below 6 m and speed <= .5 the gate holds throughout. Reference speed
    # is then <= .35, so the low-speed condition is invariant. Below
    # 5.5-q every admitted observation gives reference speed zero.
    # One step to cross that threshold travels <= .025 m. Thereafter max
    # braking from <= .5 m/s takes at most .05*(.50+.35+.20+.05)=.055 m.
    distance_floor = 5.5-q-.080
    passed = (base['continuous_state_numerical_interval_pass'] and
              initial <= level and reentry <= level < base['regions']['unsafe']['lower'] and
              6.8-q > 6 and 5.5+q < 6 and distance_floor > 5)
    if output.exists():
        raise FileExistsError(output)
    write_json(output, dict(passed=passed, base_audit_sha256=sha(safety/'aebs_journal_base/report.json'),
        maximum_calibrated_radius_m=q, safe_sublevel=level, initial_B_upper=initial, reentry_B_upper=reentry,
        conservative_lower_distance_m=distance_floor, condition='all per-step distance errors in the stratified calibrated tube',
        scope='sampled-time mathematical AEBS dynamics, 20 s; float64 interval audit, no proof of parking precision'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('safety',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    certify(a.source,a.safety,a.output)
