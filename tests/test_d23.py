from scripts.aou import d23_extract as q
import pytest
def test_sql():
    d='proj.C2025Q4R6'
    s=q.sql(d)
    assert len(q.PREV)==15 and len(q.validate(s,d,q.ALLOW))==10
    assert s.count(q.SPLIT)==6 and 'gap>=36' in s and 'BETWEEN 1 AND 35' in s
    assert 'min_heart_rate' not in s and '751-8' in s and '731-0' in s
    with pytest.raises(ValueError):q.validate(s.replace(q.SPLIT,'true',1),d,q.ALLOW)
from scripts.aou import d23_support as a
import numpy as np
def test_masks():
    x=np.full((6,5,7,4),[5000,60,20,1100.])
    x[1,0,:3,0]=0
    x[2,1,:2]=np.nan
    x[3,2:4,:2]=np.nan
    x[4,0,:2,3]=950
    x[5,0,:3,0]=10000
    keep,d=a.measurements(x)
    assert keep.tolist()==[True,True,False,False,False,True]
    assert d.aP10[1]>d.aP00[1]>0 and d.aP10[2]==0 and d.aV[2]<0
    assert d.dP10.max()==0 and not a.measurements(x,True)[0].any()
