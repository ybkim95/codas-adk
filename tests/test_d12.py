from scripts.aou.d12 import *
def test_binomial():
    for n in (150,225,500):
        for q in (.5,.9):
            x=np.arange(1,n+1)
            _,l,r=bounds(x,q)
            assert binom.cdf(l-1,n,q)+binom.sf(r-1,n,q)<=.025
def test_thresholds():
    p=pd.DataFrame(np.full((200,4),300),columns=a.ZONES)
    p['hrfatburn_days']=90
    h=np.full((200,112),1000)
    assert decision(measure(p,h))
    h[:]=1170
    assert not decision(measure(p,h))
    p.loc[:100,'hrfatburn_days']=89
    assert measure(p,h) is None and not decision(None)
def test_protection():
    x=np.ones((110,100),bool)
    assert support(x,np.arange(110)[:,None]<49) is None
    assert support(x,np.arange(110)[:,None]<70) is None
    assert support(x,np.arange(110)[:,None]<55)==[50,5500,.5]

def test_minute_guard():
    import pytest
    from codas.aou.minute_pilot import deduplicate_and_align_minute_streams as align
    s=pd.DataFrame(dict(person_id=[1]*4+[2]*2,minute_idx=[0,1,1440,1441,0,1],steps=[0,0,0,1,0,100]))
    h=s.drop(columns='steps').assign(hr_bpm=65)
    totals=pd.DataFrame(dict(person_id=[1,1,2],day_idx=[0,1,0],daily_steps=[5000,1400,100]))
    x,q=align(h,s,min_hr_minutes_per_day=1)
    assert len(x)==4 and q['zero_only_joint_days']==1 and q['low_minute_high_summary_days'] is None
    y,r=align(h,s,min_hr_minutes_per_day=1,same_bundle_daily=totals)
    assert len(y)==2 and y.person_id.eq(2).all() and y.steps.tolist()==[0,100]
    assert r['low_minute_high_summary_days']==2 and r['quarantined_days']==2 and r['wear_verified'] is False
    with pytest.raises(ValueError):align(h,s,same_bundle_daily=pd.concat([totals,totals]))
    with pytest.raises(ValueError):align(h,s,same_bundle_daily=totals,alignment_shift_min=-1)
