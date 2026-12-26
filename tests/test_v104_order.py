import numpy as np
from scipy.stats import spearmanr
from scripts.aou.v104_order import PART, pool, corr
from scripts.aou.v104_measure import spells,rmst,h2

def test_all_pools():
    assert PART.shape==(35,8) and (PART.sum(1)==4).all() and (PART[:,0]==1).all()
    assert len(np.unique(PART,axis=0))==35
    rng=np.random.default_rng(7229)
    s=np.zeros((112,1440),dtype=np.uint8)
    for i in range(112):
        for t in range(4,1410,100):
            s[i,t:t+rng.integers(1,14)]=80
        s[i,rng.choice(1440,150,replace=False)]=255
    s[0:9]=255
    ok=(s!=255).sum(1)>=600
    dy,d,e,*_=spells(s)
    x,f=pool(s)
    r=h2(s,ok,ok,ok)
    assert np.allclose([f,*x[0,:,1]],[r[k] for k in ['H2','H2a','H2b']],equal_nan=True)
    for j,alloc in enumerate(PART):
        assert np.array_equal(PART[0],[1]*4+[0]*4)
        for p in (0,1):
            base=ok&((np.arange(112)//7)%2==p)
            values=[]
            for g in (1,0):
                m=base&(alloc[np.arange(112)//14]==g)
                values.append(rmst(d[m[dy]],e[m[dy]],7) if m.sum()>=7 else np.nan)
            a,b=values
            assert np.allclose(x[j,p,:2],[(a+b)/2,a-b],equal_nan=True)
    assert np.isnan(pool(np.full_like(s,255))[1])

def test_ranks():
    x=np.random.default_rng(104).integers(0,10,(250,35,2,3))
    a=corr(x)
    for j in [0,17,34]:
        for k in range(3):
            assert np.allclose(a[j,k],spearmanr(*x[:,j,:,k].T)[0])

def test_external_calendar_gaps_and_conflicts():
    from scripts.aou.m01_lifesnaps import collect,evaluate
    import pytest
    rec=[(0,'2021-01-01T00:00:00','0'),(0,'2021-01-01T00:00:00','3'),
         (0,'2021-01-01T00:00:00','0'),(0,'2021-04-22T00:01:00','72')]
    traces,q=collect(rec)
    assert q['conflict_minutes']==1 and q['duplicate_rows']==2
    assert traces[0][min(traces[0])][0]==254
    r=evaluate(rec)
    assert r['reaches_day112']==1 and r['primary']=={'n':0}
    with pytest.raises(ValueError):
        collect(rec[-1:])
    with pytest.raises(ValueError):
        collect([(0,'2021-01-01T00:00:32','0')])

def test_external_day_112_boundary():
    from scripts.aou.m01_lifesnaps import evaluate
    from datetime import date,timedelta
    def day(i):
        stamp=(date(2020,1,1)+timedelta(days=i)).isoformat()
        for j in range(600):
            yield 0,f'{stamp}T{j//60:02}:{j%60:02}:00',str(80 if j%20>=10 else 0)
    # one week of each parity in each half
    for offset,want in [(105,1),(106,0)]:
        ix=[*range(14),*range(84,91),*range(offset,offset+7)]
        r=evaluate(row for i in ix for row in day(i))
        assert r['primary']['n']==want


def test_matching_bound():
    from scripts.aou.v104_h1_bound import maximum,person
    from scripts.aou.v104_measure import match
    # Late 1 can match either early start, late 2 only the first.
    days=np.array([0,7,56,63])
    hours=np.array([23,23,1,1])*60
    steps=np.zeros((4,10))
    steps[:,5:]=np.array([80,94,85,75])[:,None]
    ev=(days,hours,steps,np.full_like(steps,90),np.ones(4,bool))
    ok=np.ones(112,bool)
    assert match(ev,ok)['n']==1 and maximum(ev,ok)==2
    days[-1]+=1
    assert maximum(ev,ok)==1
    s=np.zeros((112,1440),np.uint8)
    s[:,60:65]=80
    h=np.full_like(s,90)
    assert person(h,s).all()
    h[56:]=255
    assert not person(h,s).any()

def test_persistent_measurement_boundaries():
    from codas.aou.scientific_memory import research_brief
    for target in ['hba1c','HbA1c','unknown']:
        s=research_brief(target)
        assert 'M02 maximum H1' in s and 'LifeSnaps v4 failed' in s
        assert 'FAM_PRIMARY_H1_H2_HOLM2' in s
    assert '10.1249/MSS.0000000000004111' in research_brief('HbA1c')

def test_public_bson_uses_only_minute_steps():
    import io,pytest
    from scripts.aou.m01_lifesnaps import steps
    bson=pytest.importorskip('bson')
    v={'type':'steps','id':1,'data':{'dateTime':'2020-02-29T10:10:00','value':'0'}}
    doc=bson.BSON.encode(v)
    other=bson.BSON.encode(dict(v,type='calories'))
    class Tiny(io.BytesIO):
        def read(self,n):
            return super().read(17)
    assert list(steps(Tiny(other+doc+other)))==[(1,'2020-02-29T10:10:00','0')]
    with pytest.raises(ValueError):
        list(steps(Tiny(doc[:-1])))
