"""Frozen V10.4b correction review. Existing Workbench discovery inputs only.
The stand-alone deployment places a copy of the corrected transition engine under
v104b_engine.py beside this file in the unmodified 42dee2c source directory.
No SQL, new outcomes, participant output, artifact replacement or model calls.
"""
from pathlib import Path
import os
import json
import numpy as np
import pandas as pd
from scripts.aou import v104_score as score
from scripts.aou.v104_measure import digest, ROOT
from scripts.aou.v104_summary import load, band, rnd, vec

def relevant_conflict(p, a):
    """Only the actual prior visit, index and selected outcome are used."""
    if not a.index.is_unique or p.duplicated(['person_index','days_from_start']).any():
        raise ValueError('ambiguous lab row')
    spread=p.set_index(['person_index','days_from_start']).spread
    conflict=pd.Series(False,index=a.index)
    for visit in ['t_earlier','t_index','t_future_observed']:
        idx=pd.MultiIndex.from_arrays([a.index,a[visit]])
        v=spread.reindex(idx).to_numpy(float)
        if not np.isfinite(v).all():
            raise ValueError('missing source laboratory summary')
        conflict |= v>.5
    return conflict

def daily_parity(old,new):
    return all(old['models'][m][k]==new['models'][m][k]
        for m in ['M0','M1','Mraw','M2','Persistence','No_Change']
        for k in ['mae','r2_future_level'])

def diagnostic(p,z,original):
    a,_=score.episodes(p,target='hba1c',episode_mode='one_per_person')
    a=a[a.sensor_evaluable_at_index==1].set_index('person_index')
    e=score.eligibility(p)
    if not z.index.equals(e.index[e.wear_ok]) or not a.index.sort_values().equals(e.index[e.label & e.wear_ok]):
        raise ValueError('population changed')
    f=a.join(e[['sleep_variability']],validate='one_to_one').join(z,validate='one_to_one').sort_index()
    if not f.index.is_unique or not f.t_index.eq(e.loc[f.index,'locked_day']).all():
        raise ValueError('index mismatch')
    clean=~relevant_conflict(p,f)
    # Holding selected follow-up labs fixed, remove all non-index future features.
    # Measured predictor columns must remain identical row for row.
    edited=p.copy()
    cols=[c for c in p if c not in ['person_index','days_from_start','locked_day','hba1c']]
    edited.loc[edited.days_from_start>edited.locked_day,cols]=np.nan
    b,_=score.episodes(edited,target='hba1c',episode_mode='one_per_person')
    b=b[b.sensor_evaluable_at_index==1].set_index('person_index').sort_index()
    fields=[k for k in score.RAW if k in a]+['future_target','t_future_observed']
    if not f[fields].equals(b[fields]):
        raise ValueError('future metadata affected predictors')
    out={'future_metadata_parity':True}
    for k in ('H1','H2'):
        sub=f[f[k].notna()]
        record=original[k]
        if len(sub)!=record['n']:
            raise ValueError('sample mismatch')
        if len(sub)<50:
            out[k]='suppressed'
            continue
        est=score.hc3(sub,k)
        pred=score.predict(sub,k)
        y=sub.future_target.to_numpy(float)
        r2=1-np.mean((pred-y[:,None])**2,axis=0)/np.var(y)
        if not np.allclose(r2,record['perf']['level_r2'],atol=1e-8,rtol=0):
            raise ValueError('original prediction mismatch')
        if est is None or not np.isclose(est['beta'],record['primary']['beta'],atol=1e-8,rtol=0):
            raise ValueError('original coefficient mismatch')
        recheck=score.hc3(sub[clean.reindex(sub.index)],k)
        def safe(v):
            return [rnd(v['beta']),*vec(v['ci'])] if v and v['n']>=50 else None
        out[k]={'primary_parity':True,'old_no_conflict':safe(record['no_conflict']),
                'corrected_no_conflict':safe(recheck)}
    return out

def run():
    if __package__:
        raise RuntimeError('Run stand-alone in the original source root only')
    import v104b_engine as fixed
    from codas.core import transition_engine as before
    os.umask(0o077)
    dest=ROOT/'correction_104b'
    if digest(Path(before.__file__))!='9b919dd3f0108a9b2e680c0dcb06d11ab33b9071fdf38ca281b14f353a840a2a':
        raise ValueError('unexpected original code')
    manifest=load('verified_manifest')
    for name in ('v7_hba1c.timeline.csv','daily.json','features.csv','score.json','quality.json'):
        if digest(ROOT/name)!=manifest[name]:
            raise ValueError('unverified input')
    for k in ('score','measure','panel','summary'):
        name='v104_'+k+'.py'
        if digest(Path('scripts/aou')/name)!=manifest[name]:
            raise ValueError('changed scorer')
    p=score.read_panel()
    z=pd.read_csv(ROOT/'features.csv').set_index('person_index')
    prev=load('daily')
    args=dict(target='hba1c',episode_mode='one_per_person',independent_lab_timeline=True,
              n_splits=5,n_boot=2000,n_repeats_nested=3,seed=42)
    report={'protocol':'d3d6b48','new_claim':False,'script':digest(Path(__file__)),
            'engine':digest(Path(fixed.__file__)),'manifest':digest(ROOT/'verified_manifest.json')}
    print('INPUTS_CHECKED',flush=True)
    report['minute']=diagnostic(p,z,load('score'))
    print('MINUTE_PARITY_OK',flush=True)
    replay=before.run_prospective_prediction_tournament(p,**args)
    report['original_replay']=daily_parity(prev,replay)
    if not report['original_replay']:
        raise ValueError('original daily replay mismatch')
    print('DAILY_PARITY_OK',flush=True)
    current=fixed.run_prospective_prediction_tournament(p,**args)
    if current['identical_evaluation_sample_and_splits']!=replay['identical_evaluation_sample_and_splits']:
        raise ValueError('cohort changed')
    if current['models']['Mraw']!=replay['models']['Mraw']:
        raise ValueError('raw estimates changed')
    n=current['identical_evaluation_sample_and_splits']['n_persons']
    count=current['n_observed_candidate_changes']
    if min(count,n)<100:
        raise ValueError('insufficient support')
    ep,_=fixed.build_fixed_horizon_prospective_episodes(p,target='hba1c',episode_mode='one_per_person')
    ep=ep[ep.sensor_evaluable_at_index==1]
    if len(ep)!=n:
        raise ValueError('wrong sample')
    report.update(people_floor25=band(n),complete_change_floor25=band(count),
        partial_zone_floor25=band(np.logical_or.reduce([(ep[t+'hrfatburn_minute_in_zone_mean'].notna()
            & ep[t+'hrcardio_minute_in_zone_mean'].isna()) for t in ('','prev_')]).sum()),
        choices=current['training_selected_conventional_by_fold'],
        updated_m2=vec([current['models']['M2'][k] for k in ('r2_future_level','mae')]),
        slope=current['models']['M2']['calibration']['slope'],
        selected_r2=current['models']['Training_Selected_Best_Conventional']['r2_future_level'],
        paired={k:vec([v['delta_r2_future_level'],*v['delta_r2_future_level_ci95_conditional_oof'],
                       v['delta_mae_improvement']]) for k,v in current['paired_contrasts'].items()},
        full_r2={k:vec([r['full_population_with_m0_fallback'][m] for m in
                    ['r2_m0_full_population','r2_m2_with_m0_fallback_full_population']])
                 for k,r in [('original',prev),('corrected',current)]},
        decision=current['tournament_decision']['development_verdict'])
    # Internal reports can contain unrounded counts. Only the filtered summary goes to stdout.
    payload=json.dumps(report,allow_nan=False)
    dest.mkdir(exist_ok=False)
    for name,d in [('daily',current),('summary',report),('settings',args)]:
        with (dest/(name+'.json')).open('x') as out:
            json.dump(d,out,default=str)
    print(payload,flush=True)

if __name__=='__main__':
    try:
        run()
    except Exception as exc:
        import traceback
        entry=traceback.extract_tb(exc.__traceback__)[-1]
        print("STOPPED",type(exc).__name__,Path(entry.filename).name,entry.lineno,flush=True)
        raise
