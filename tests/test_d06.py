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
