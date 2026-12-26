import numpy as np
import pytest
from scripts.aou import d06 as u
from codas.core.d06_loop import compile_spec
def test_symmetry():
    s=np.zeros((6,1440),dtype=np.uint8)
    h=np.full_like(s,70)
    s[:,700]=70
    h[:,706]=74
    e=u.events(h,s)
    assert len(e)==12 and u.value(h,u.match(e,4))[0]==pytest.approx(4)
    assert u.value(h[:,::-1],u.match(u.events(h[:,::-1],s[:,::-1]),4))[0]==pytest.approx(-4)
    s[:,701]=255
    assert len(u.events(h,s))==6 and not u.events(h,s)[:,3].any()
    s[:,701]=1
    assert np.array_equal(u.events(h,s)[:,4],1-u.events(h,s)[:,3])
    s[:,701]=0
    h[:,726]=255
    assert not u.events(h,s)[:,3].any()
    assert u.match(u.events(h,s),4) is None
def test_clock_and_pattern():
    s=np.zeros((8,1440),dtype=np.uint8)
    h=np.full_like(s,70)
    s[:,720]=60
    assert u.match(u.events(h,s),4) is None
    s[:,720]=0
    s[:,20]=59
    assert not len(u.events(h,s))
    s[:,20]=60
    assert len(u.events(h,s))==8
def test_decision():
    s=np.zeros((8,1440),dtype=np.uint8)
    h=np.full_like(s,70)
    s[:,700]=60
    h[:,705:708]=67
    def evaluate(): return u.evaluate(np.tile(np.stack([h,s]),(10,1,1,1)),np.ones(10,bool),5,5)
    assert evaluate()['passed']
    h[:,686]=h[:,726]=67
    assert not evaluate()['passed']
    h[:,686]=h[:,726]=70
    h[:,705:708]=73
    assert not evaluate()['passed']
def test_strict_vocabulary():
    spec=dict(delay='5',width='1',cadence='60',direction='negative',control='symmetric_zero')
    v=compile_spec(spec)
    assert v['expression']==u.EXPR and v['direction']==u.DIRECTION and 'below' in v['definition']
    for key in [*spec,'rationale']:
        with pytest.raises(ValueError): compile_spec(dict(spec,**{key:'steps'}))
def test_conflicting_signs_not_ordered_away():
    from codas.core.measurement_decision import typed_pool
    a=dict(expression='hr',direction=1)
    b=dict(expression='hr',direction=-1)
    result=typed_pool({'b':b,'a':a})
    assert result==typed_pool({'a':a,'b':b})==dict(conflicts={'hr':['a','b']},eligible={})
    with pytest.raises(ValueError): typed_pool({'a':dict(a,direction=True)})
def test_direction_displacement_and_margin():
    from codas.core.measurement_decision import contrast_decision,forecast_decision
    r=dict(center=[2,1.5,2.5],net=[2,1.1,2.9],zero=[1,0,2],near=[1,2],far=[2,-2],passed=False,time_check=True)
    assert contrast_decision(r,-1)['status']=='FALSIFIED'
    assert not contrast_decision(r,1)['advance']
    assert contrast_decision(dict(r,far=[0,0],passed=True),1)['advance']
    with pytest.raises(ValueError): contrast_decision(dict(r,passed=True),1)
    with pytest.raises(ValueError): contrast_decision(dict(r,far=[0,np.nan]),1)
    q=dict(activity=dict(gain=[1,.1,1.3],plus5=[1,.1,2],lag=[1,.1,2]),passed=False,
        stable=[50,50,1,.1,2],strict=[50,50,1,.1,2],unavailable=dict(gain=[0,-1,1]))
    assert forecast_decision(q,1.2)['status']=='CHALLENGED'
    assert forecast_decision(q,1.4)['status']=='FALSIFIED'
def test_review_rejects_truthy_strings():
    from scripts.aou.discovery_review import gate
    s=dict(expression='a',direction=1)
    r=dict(expression='a',source_verified=True,endpoint_verified=True,prose_direction=1,
        temporal_order='predictor_before_target',new_relative_to_baseline=True,falsifier_logic_verified=True)
    for k in ['endpoint_verified','source_verified','prose_direction']:
        assert gate(s,{**r,k:'false'})!='eligible_for_lock'
    assert gate(dict(s,direction=True),r)=='invalid'
@pytest.mark.parametrize('disagree',[True,False])
def test_selection_replay_without_calls(disagree,tmp_path,monkeypatch):
    from codas.core import d06_loop
    import json
    models=tmp_path/'model'
    models.mkdir()
    def fake(root,name,i,seed,q,schema):
        if name.startswith('R'):
            assert not disagree
            val=dict(first='P00',second='P01')
        else:
            val=dict(delay='2' if name.endswith('0') else '5',width='1',cadence='60',
                     direction='negative' if disagree and name=='P10' else 'positive',control='symmetric_zero')
        (root/(name+'.json')).write_text(json.dumps(val))
        return val
    monkeypatch.setattr(d06_loop,'get',fake)
    r=d06_loop.run(models)
    assert r['selected']==(None if disagree else 'P00')
    monkeypatch.setattr(d06_loop,'get',lambda root,name,*a:json.loads((root/(name+'.json')).read_text()))
    assert d06_loop.run(models,replay=True)==r
    with pytest.raises(ValueError): d06_loop.run(models)
    (models/'P00.json').write_text('{}')
    with pytest.raises(ValueError): d06_loop.run(models,replay=True)
