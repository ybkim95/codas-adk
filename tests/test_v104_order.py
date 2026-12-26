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
