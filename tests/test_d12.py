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
