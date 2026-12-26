"""Loss scale at a strong target using empirical predictors and simulated outcomes only."""
from d15_eval import *
from scipy.optimize import brentq
def pilot(a,p):
    x,k=design(a,p)
    z=scale(x,k)
    h=np.column_stack((np.ones(len(p)),z[:,:-1]))
    e=z[:,-1]-h@np.linalg.lstsq(h,z[:,-1],rcond=None)[0]
    e/=e.std()
    h0=.25*z[:,0]+.3*z[:,15]+.35*z[:,17]
    def prob(v):return expit(v+brentq(lambda b:expit(v+b).mean()-.042,-20,20))
    u=prob(h0)
    def gain(b):
        v=prob(h0-b*e)
        return (loss(v,u)-loss(v,v)).mean()
    b=brentq(lambda b:gain(b)-.004,0,2)
    v=prob(h0-b*e)
    sd=np.sqrt((v*(loss(1,u)-loss(1,v))**2+(1-v)*(loss(0,u)-loss(0,v))**2).mean()-.004**2)
    return dict(simulated_sd=rnd(sd),assumed_slope=rnd(b))
if __name__=='__main__':
    os.umask(0o077)
    t=time.monotonic()
    a,p=load('dev')
    emit(dict(pilot(a,clean(p)),elapsed=round(time.monotonic()-t,3)),ROOT/'pilot.json')
