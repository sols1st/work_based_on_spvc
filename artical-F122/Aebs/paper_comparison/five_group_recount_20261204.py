"""Independent NumPy recount of frozen matched trials and new server diagnostics."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from Aebs.curve_braking.plant import margins

CONDS = ('clean','dark','bright','contrast_low','contrast_high','blur10','blur20')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1 << 20),b''):
            h.update(chunk)
    return h.hexdigest()


def rank(scores,alpha=.05):
    k=math.ceil((len(scores)+1)*(1-alpha)); assert k<=len(scores)
    return float(np.sort(scores)[k-1]),k


def same(a,b,keys):
    for key in keys:
        np.testing.assert_array_equal(a[key],b[key])


def paired(a,b):
    d=np.asarray(a).astype(float)-np.asarray(b).astype(float)
    rng=np.random.default_rng(2026120403)
    samples=np.concatenate([d[rng.integers(0,len(d),size=(250,len(d)))].mean(1) for _ in range(16)])
    return dict(diff=float(d.mean()), ci95=np.quantile(samples,[.025,.975]).tolist(),
                first_better_on_numeric_scale=int((d>0).sum()),second_better_on_numeric_scale=int((d<0).sum()))


def hit(q,cal,test):
    qhat,k=rank(cal)
    assert abs(q-qhat)<1e-9
    return dict(q=q,rank=k,n_cal=len(cal),n_test=len(test),covered=int((test<=q).sum()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args(); r=a.results; used={}
    def read(name):
        f=r/name; used[str(name)]=sha(f);return json.loads(f.read_text())
    def load(name):
        f=r/name; used[str(name)]=sha(f)
        with np.load(f) as data: return dict(data)
    ar='aebs_matched_complete_20261125/evaluation'; fr='paper_claims_matched_r1/fresh_camera'
    lr='lane_matched_complete_20261125'; lp='paper_claims_matched_r1/lane'
    new='five_group_evidence_20261204'
    def static(y,t):
        err=y-t
        return dict(mae_cm=float(abs(err).mean()*100),p95_cm=float(np.quantile(abs(err),.95)*100),signed_cm=float(err.mean()*100))
    aebs={}; clean_cal={}
    for cond in CONDS:
        f=load(f'{ar}/{cond}_static.npz'); test={}; arms={}
        for name in ('ours','spvc'):
            c=load(f'{ar}/{cond}__{name}__calibration.npz');t=load(f'{ar}/{cond}__{name}__test.npz')
            if cond=='clean': clean_cal[name]=c
            test[name]=t; q,k=rank(c['scores'])
            success=t['outcomes']=='success'
            arms[name]=dict(**static(f[name],f['distance_m']), n_test=len(success),success=int(success.sum()),
                outcomes={str(x):int((t['outcomes']==x).sum()) for x in np.unique(t['outcomes'])},
                mean_success_s=float(t['time_to_goal_capped_seconds'][success].mean()) if success.any() else None,
                mean_capped_s=float(t['time_to_goal_capped_seconds'].mean()),
                cp=hit(q,c['scores'],t['scores']))
        same(test['ours'],test['spvc'],('initial','appearance'))
        aebs[cond]=arms
    fresh={k:load(f'{fr}/{k}.npz') for k in ('ours','spvc')}
    same(fresh['ours'],fresh['spvc'],('initial','appearance'))
    fr_report=read(f'{fr}/summary.json'); audit=read(f'{fr}/interval_audit.json')
    result=dict(aebs=aebs,fresh_aebs={k:hit(rank(clean_cal[k]['scores'])[0],clean_cal[k]['scores'],fresh[k]['scores']) for k in fresh})
    result['fresh_aebs'].update(audit=audit, archived=fr_report,
        success_delta=paired(fresh['ours']['outcomes']=='success',fresh['spvc']['outcomes']=='success'),
        capped_time_delta=paired(fresh['ours']['time_to_goal_capped_seconds'],fresh['spvc']['time_to_goal_capped_seconds']))
    lane={}; tolerances=[3,5,6,8,10]
    for stage,root,names in [('first',lr,{'ours':'evaluation_own/own','spvt':'evaluation_native/spvt'}),
                             ('repaired',f'{lr}/own_certificate_repair_verified/fresh_paired',{'ours':'own_repaired','spvt':'spvt'})]:
        rows={k:load(f'{root}/{n}_test.npz') for k,n in names.items()}
        cal={k:load(f'{root}/{n}_calibration.npz') for k,n in names.items()}
        np.testing.assert_array_equal(rows['ours']['states'][:,0],rows['spvt']['states'][:,0])
        lane[stage]={}
        lists={}
        for k,t in rows.items():
            y=abs(t['states'][...,0]); safe=y.max(1)<=80
            score=np.max(abs(t['action_gap_deg']),1); np.testing.assert_allclose(score,t['action_score_deg']);
            q,_=rank(cal[k]['action_score_deg']); capture=hit(q,cal[k]['action_score_deg'],score)
            post=y[:,40:].max(1); v=[safe&(post<=e) for e in tolerances]
            rmse=np.sqrt((y[:,1:]**2).mean(1)); turn=30*abs(np.diff(t['actions'],axis=1))
            lane[stage][k]=dict(n=len(y),safe=int(safe.sum()), rmse_cm=float(rmse.mean()),
                settled_capped_s=float(t['settled_s'].mean()), strict_by_cm={str(c):int(vv.sum()) for c,vv in zip(tolerances,v)},
                mean_action_change_deg=float(turn.mean()),p95_action_change_deg=float(np.quantile(turn,.95)),action_cp_deg=capture)
            if 'observation_residual' in t:
                sc=np.max(abs(t['observation_residual']),axis=(1,2));np.testing.assert_allclose(sc,t['observation_score']);
                oc=cal[k]['observation_score'];lane[stage][k]['observation_cp']=hit(rank(oc)[0],oc,sc)
            lists[k]=dict(rmse=rmse, strict5=v[1])
        lane[stage]['paired_ours_minus_spvt']={k:paired(lists['ours'][k],lists['spvt'][k]) for k in lists['ours']}
    result['lane']=lane
    result['lane_200']=read(f'{lp}/nominal_summary.json')
    result['lane_cert_160']=read(f'{lr}/own_certificate_repair_verified/final_fresh_q/certificate.json')
    result['reach_native']={k:read(f'{lp}/{k}/summary.json') for k in ('prefix_bound_gap_crown_float','prefix_safety_loss_crown_float','ours_prefix_s4')}
    bk='paper_backend_comparison_20261118_v1'
    eligible=read(f'{bk}/spvc_summary_resolved.json')
    rb=read(f'{bk}/aebs/current.json'); reach=read(f'{bk}/aebs/spvt_global_strengthened.json')
    result['old_matched_backend']=dict(spvc=eligible['rows'][0],
        robust={k:rb[k] for k in ('elapsed_seconds','checked_cells','passed','status')},
        strengthened_reach={k:reach[k] for k in ('all_contexts_certified','total_wall_seconds','total_timeout_seconds')})
    cr='three_way_precision_server_r1/curve'; ch={k:load(f'{cr}/{k}/test.npz') for k in ('own_original','spvc','spvt')}
    ch['ours']=load(f'{cr}/own/test.npz'); t0=ch['ours']; table={}
    for k,t in ch.items():
        np.testing.assert_allclose(t0['states'][:,0],t['states'][:,0],rtol=0,atol=1e-6)
        same(t0,t,('kappas',)); s=t['states']; l,d=margins(s,t['kappas'][:,None]); safe=((l>0)&(d>0)).all(1)
        stopped=s[:,-1,3]==0; error=abs(s[:,-1,2]-4.); lateral=s[:,1:,0]
        if 'unsafe' in t: np.testing.assert_array_equal(~safe,t['unsafe'])
        table[k]=dict(n=len(s),safe=int(safe.sum()),stopped=int(stopped.sum()),min_body_lane_cm=float(l.min()*100),
          min_body_obstacle_cm=float(d.min()*100),stop_tolerance={str(cm):int((safe&stopped&(error<=cm/100+1e-8)).sum()) for cm in (5,10,20,40)},
          joint_10cm_stop_and_10cm_lateral_all_successors=int((safe&stopped&(error<=.10+1e-8)&(abs(lateral).max(1)<=.10)).sum()))
    result['curve']=table
    result['fusion']=read('paper_controller_image_confirmation_20261118_v2/summary.json')
    fusion={}
    for k in ('anchor','spvt_first_seed'):
        base=f'{new}/fusion/{k}'
        if not (r/f'{base}/holdout.npz').exists(): continue
        c=load(f'{base}/calibration.npz'); t=load(f'{base}/holdout.npz')
        if k=='anchor': common=t
        else:
            same(common,t,('kappas','episode_seeds'))
            np.testing.assert_array_equal(common['states'][:,0],t['states'][:,0])
        cert=read(f'{base}/current_new_cp.json')
        cp=hit(rank(c['scores'])[0],c['scores'],t['scores'])
        fusion[k]=dict(cp=cp, safe=int((~t['unsafe']).sum()),
            action_change_rad=float(.45*abs(np.diff(t['actions'],axis=1)).mean()),
            mean_lateral_cm=float(100*abs(t['states'][:,1:,0]).mean()),
            certificate={i:cert[i] for i in ('status','passed','elapsed_seconds') if i in cert})
    if fusion: result['fusion_raw_recount']=fusion
    for file in ('front/summary.json','gray/gray_probe.json','refined/summary.json','cells/certificate.json','cross/summary.json','native_action/summary.json'):
        f=f'{new}/{file}'
        if (r/f).exists(): result[file]=read(f)
    if 'cross/summary.json' in result:
        cross={}
        in_tube_unsafe={}
        for arm,info in result['cross/summary.json'].items():
            c=load(f'{new}/cross/{arm}__calibration.npz'); t=load(f'{new}/cross/{arm}__test.npz')
            if not cross: c_ref,t_ref=c,t
            same(c,c_ref,('initial','appearance')); same(t,t_ref,('initial','appearance'))
            assert np.count_nonzero(t['outcomes']=='success')==info['outcomes']['success']
            assert abs(t['time_to_goal_capped_seconds'].mean()-info['time_to_goal_capped_seconds']['mean'])<1e-9
            assert hit(info['q_m'],c['scores'],t['scores'])['covered']==info['covered']
            cross[arm]=t
            in_tube_unsafe[arm]=int(((t['outcomes']=='unsafe') & (t['scores']<=info['q_m'])).sum())
        result['cross_in_tube_unsafe']=in_tube_unsafe
    if 'front/summary.json' in result:
        front=load(f'{new}/front/predictions.npz')
        base=load(f'{ar}/clean_static.npz'); same(front,base,('files','distance_m'))
        for cond in CONDS:
            original=load(f'{ar}/{cond}_static.npz')
            np.testing.assert_allclose(original['spvc'],front[f'published_recipe_retrain__{cond}'],rtol=0,atol=1e-5)
    if 'cells/certificate.json' in result and 'refined/summary.json' in result:
        cells=result['cells/certificate.json']; refined=result['refined/summary.json']
        assert cells['actor_sha256']==refined['actor_sha256']==result['reach_native']['ours_prefix_s4']['model_sha256']
        assert cells['radius']==refined['radius']==result['reach_native']['ours_prefix_s4']['radius']
        mesh=load(f'{new}/cells/cell_set.npz')
        assert int((mesh['required'] & ~mesh['certified']).sum())==cells['initial_cells_missing']==0
        prefix=load(f'{new}/refined/prefix.npz')['prefix']
        assert [(row['horizon'],row['certified']) for row in refined['steps']]==[(row['horizon'],int((prefix>=row['horizon']).sum())) for row in refined['steps']]
    result['source_sha256']=used
    a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


if __name__=='__main__': main()
