"""V10.4b fixes. Synthetic inputs only."""
import numpy as np
import pandas as pd
import pytest
from codas.core import transition_engine as eng
from scripts.aou.v104b_review import relevant_conflict

def test_missing_cardio_is_not_zero_and_unavailable_proxy_stays_missing():
    df=pd.DataFrame(dict(hrfatburn_minute_in_zone_mean=np.arange(22)+4.,
        hrcardio_minute_in_zone_mean=np.arange(22,dtype=float),
        act_steps_mean=np.arange(22)+1000.,dt_prior_days=120,hr_mean_mean=74.))
    df.loc[1,'hrcardio_minute_in_zone_mean']=np.nan
    tf=eng.fit_training_only_candidate_transforms(df)
    a=eng.apply_training_only_candidate_transforms(df,tf)
    assert np.isfinite(a.frozen_candidate_cost_idx[0]) and np.isnan(a.frozen_candidate_cost_idx[1])
    b=df.drop(columns='hrcardio_minute_in_zone_mean')
    assert eng.apply_training_only_candidate_transforms(b,eng.fit_training_only_candidate_transforms(b)).frozen_candidate_cost_idx.isna().all()
    df.loc[1,'hrfatburn_minute_in_zone_mean']=700
    assert tf==eng.fit_training_only_candidate_transforms(df)

def test_lab_conflict_ignores_other_future_visits():
    p=pd.DataFrame(dict(person_index=1,days_from_start=[0,90,160,270,290],spread=[0,0,3,0,2]))
    a=pd.DataFrame(dict(t_earlier=[0],t_index=[90],t_future_observed=[270]),index=[1])
    assert not relevant_conflict(p,a).any()
    for i in [0,1,3]:
        b=p.copy()
        b.loc[i,'spread']=1
        assert relevant_conflict(b,a).all()
    with pytest.raises(ValueError):
        relevant_conflict(p.drop(3),a)

@pytest.mark.parametrize('bad',['future_target','_diag_realized_future_gap_days','t_index','ipcw_weight'])
def test_episode_column_collision(bad):
    p=pd.DataFrame(dict(person_index=1,days_from_start=[0,90,270],hba1c=[5,6,7]))
    p[bad]=77
    with pytest.raises(ValueError,match='reserved'):
        eng.build_fixed_horizon_prospective_episodes(p,target='hba1c',precomputed_candidate_col=bad)

def test_simple_reference_can_win():
    rows=[]
    for i in range(115):
        for j,t in enumerate((0,90,270)):
            rows.append(dict(person_index=i,days_from_start=t,hba1c=5.+i/100,
                act_steps_mean=3000+i+j,hrfatburn_minute_in_zone_mean=i%30,
                hrcardio_minute_in_zone_mean=i%10,index_wear_ok=int(i<98)))
    r=eng.run_prospective_prediction_tournament(pd.DataFrame(rows),target='hba1c',
        episode_mode='one_per_person',n_splits=3,n_boot=55,n_repeats_nested=1)
    assert r['training_selected_conventional_by_fold']==['No_Change']*3
    assert r['models']['Training_Selected_Best_Conventional']['mae']==0.
    assert 'M2_vs_Persistence' in r['paired_contrasts']
    assert r['full_population_with_m0_fallback']['sensor_coverage_fraction']<1
    assert not r['tournament_decision']['passes_prespecified_confirmation_recommendation_gate']

def test_closed_score_cannot_be_replaced(tmp_path,monkeypatch):
    from scripts.aou import v104_score
    monkeypatch.setattr(v104_score,'ROOT',tmp_path)
    (tmp_path/'quality.json').write_text('{}')
    (tmp_path/'score.json').write_text('original')
    with pytest.raises(FileExistsError):
        v104_score.run()
    assert (tmp_path/'score.json').read_text()=='original'
