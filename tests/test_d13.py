from scripts.aou.d13_support import *
from scripts.aou.d13_extract import sql,validate
from scripts.aou.d13_plan import screen
import pytest

def day(k):
    return dict(rel=k,st=4000,lt=155,mv=10,copies=1,wear=1270,nz=4,dup=1)

def test_calendar():
    rows=[day(o+i) for o in PERIODS for i in range(4)]
    a=parse(json.dumps(rows))
    assert a.shape==(4,7,5) and np.isfinite(a).sum()==80
    assert masks(a[None],np.array([0]),'main')[1].all()
    for field,value in [('dup',2),('copies',2),('nz',3),('mv',None),('wear',899),('st',45001)]:
        b=parse(json.dumps([dict(rows[0],**{field:value})]+rows[1:]))
        assert not masks(b[None],np.array([0]),'main')[1].any()
    for bad in [day(0),day(-63),day(28)]:
        with pytest.raises(ValueError):parse(json.dumps(rows+[bad]))

def test_support():
    a=np.tile(parse(json.dumps([day(o+i) for o in PERIODS for i in range(7)])),(1000,1,1,1))
    a[:200]=np.nan
    a[200:300,2:]=np.nan
    r=np.zeros(len(a),int)
    d=audit(a,r)
    assert d['main']==700 and d['pre']==800 and d['retained']==.875
    a[:,2:,:,2]*=3
    assert audit(a,r)==d
    assert all(g['0.35']['ready_for_design_review'] for g in screen(d).values())
    a[300:600,3]=np.nan
    assert not screen(audit(a,r))['L']['0.35']['ready_for_design_review']

def test_scope():
    d='xyz.C2025Q4R6'
    q=sql(d)
    assert len(validate(q,d))==4 and 'D04:' in q
    with pytest.raises(ValueError):validate(q+';',d)
