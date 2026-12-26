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

def fixture():
    a=np.tile(parse(json.dumps([day(o+i) for o in PERIODS for i in range(7)])),(400,1,1,1))
    rng=np.random.default_rng(88)
    a[:,:,:,:3]*=rng.uniform(.9,1.1,size=a[:,:,:,:3].shape)
    a[:,2,:,[0,2]]*=.45
    a[:,3,:,[0,2]]*=.85
    return a,np.zeros(len(a),int)

def test_effects():
    from scripts.aou.d13_eval import score
    a,r=fixture()
    for k in ['R','L']:
        x=score(a,r,k)
        assert x['passed'] and x['primary'][0]<-.6 and x['rebound'][0]>.5
        assert not score(a[:,[0,2,1,3]],r,k)['passed']
        assert not score(a,r+1,k)['eligible']
        assert not score(a[:125],r[:125],k)['eligible'] and score(a[:125],r[:125],k,True)['passed']
    a[:,0,:,[0,2]]*=1.7
    assert not score(a,r,'R')['checks']['placebo']
    a[:,3,:]=np.nan
    assert not score(a,r,'R')['eligible']

def test_opposite_and_bounds():
    from scripts.aou.d13_eval import assess,score
    a,r=fixture()
    x=score(a,r,'L')
    x['primary'][2]=-.1
    x['rebound'][1]=.05
    x['mv'][2]=0
    q=assess(x,'L')
    assert not any(q[k] for k in ['primary','rebound','numerator'])

def test_volume():
    from scripts.aou.d13_audit import paired,block
    ref=np.array([[4.,1.],[4.09,2.]])
    early=np.array([[4.01,0.],[3.91,0.]])
    z=paired(ref,early)
    assert z[1]==-1.5 and paired(ref[:1],early) is None
    assert paired(ref,early+2) is None
    raw=json.dumps([day(o+i) for o in PERIODS for i in range(4)])
    assert len(block(dict(days_json=raw,again=0),'main'))==4
    assert block(dict(days_json=raw,again=1),'no_later') is None

def test_alternate_calculation(tmp_path,monkeypatch):
    from scripts.aou.d13_audit import verify
    from scripts.aou.d13_eval import score
    from scripts.aou import d13_support
    a,r=fixture()
    monkeypatch.setattr(d13_support,'ROOT',tmp_path)
    raw=[json.dumps([dict(day(d0+i),st=dayval[0],lt=dayval[1],mv=dayval[2]) for j,d0 in enumerate(PERIODS) for i,dayval in enumerate(x[j])]) for x in a]
    f=tmp_path/'reserved.csv'
    pd.DataFrame(dict(pid=np.arange(400)*10+7,again=r,days_json=raw)).to_csv(f,index=False)
    (tmp_path/'qc.json').write_text(json.dumps({'reserved':sha(f)}))
    out={k:score(a,r,k,True) for k in ('R','L')}
    assert verify('reserved',out)
    out['L']['primary'][0]=1
    with pytest.raises(ValueError):verify('reserved',out)

def test_claim_boundary():
    from scripts.aou.d13_close import decisions
    from scripts.aou.d13_eval import score
    a,r=fixture()
    x={k:score(a,r,k) for k in ('R','L')}
    check=dict(parity=True,volume=dict(n=100,steps=[0,-.01,.01],matched=[.1,-.1,.3],qualified=False))
    outcome=decisions(x,dict(x,parity=True,volume=None),check)
    assert outcome==dict(R=True,L=True,volume_independent=False,clinical_promotion=False)
    with pytest.raises(ValueError):decisions(x,dict(x,parity=True,volume=True),check)
    x['L']['primary'][0]=20
    with pytest.raises(ValueError):decisions(x,dict(x,parity=True,volume=None),check)
