from scripts.aou.d10 import *
import pytest

def test_select():
    p=pd.DataFrame([[i,k,30,1] for i in range(100) for k in [0,30,60]],columns=KEY)
    ids=np.arange(100)
    ix,e=select(p.iloc[::-1],ids)
    assert len(e)==70 and np.array_equal(e.person_index,ids[ix]) and e.days_from_start.eq(30).all()
    for bad in (ids[::-1],ids[:-1],ids+1):
        with pytest.raises(ValueError):select(p,bad)
    with pytest.raises(ValueError):select(pd.concat([p,p]),ids)
    p.loc[0,'index_wear_ok']=0
    with pytest.raises(ValueError):select(p,ids)

def test_proxy():
    m=np.full((200,112),905)
    m[:,:22]=0
    z=pd.DataFrame(np.full((200,4),225),columns=ZONES)
    z['hrfatburn_days']=90
    z.loc[:99,'hrfatburn_days']=89
    j=m.copy()
    j[150:]=800
    x=proxy(z,m,j)
    assert x['n']==100 and x['hr']==[-5,5,5,None,None] and x['joint'][3]==.5
    z.loc[100:,ZONES[0]]=np.nan
    assert proxy(z,m,j) is None

def test_shift():
    d=np.tile(np.arange(112)*200.+100,(100,1))
    j=np.full_like(d,1200)
    r=steps(d,d,j,1200)
    assert r['matched']==[100,9800] and r['med'][0]==0 and min(r['excess'])>0
    assert steps(d,np.roll(d,1,axis=1),j,900)['excess'][0]<0
    d[:,27:]=np.nan
    assert 'matched' not in steps(d,d,j,1200)
    assert steps(d,d,j*0,900) is None

def test_rare():
    m=np.ones((100,100),bool)
    assert rate(m,np.arange(100)[:,None]<49) is None
    assert rate(m,np.arange(100)[:,None]<50)==.5

def test_full_stream():
    a=np.full((4,2,112,1440),255,dtype=np.uint8)
    a[3,0,0,:]=60
    a[3,1,0,:900]=3
    h,j,v=extract(a,[3,2])
    assert h.shape==j.shape==v.shape==(2,112)
    assert h[0,0]==1440 and j[0,0]==900 and v[0,0]==2700 and v.sum()==2700
