import io
import zipfile
import numpy as np
import pandas as pd
import pytest
from scripts.aou.e01_stanford import series, evaluate, decode

def test_missing_sparse_absence_and_duplicates():
    head=b'datetime,steps\n'
    empty=series(head)
    sparse=series(head+b'2022-01-01 12:01:00,64\n2022-01-01 12:03:00,65\n')
    assert sparse[0]['reason']=='no_explicit_zero_in_window'
    assert sparse[1] is None
    conflict=series(head+b'2022-01-01 10:00:00,0\n2022-01-01 10:00:00,40\n'
        b'2022-01-01 10:02:00,60\n2022-01-01 10:02:00,60\n2022-04-22 09:00:00,260\n')
    assert conflict[0]['conflicts']==1 and conflict[0]['duplicates']==2
    assert conflict[0]['zero112']==0 and conflict[0]['invalid']==1
    assert conflict[0]['span']==112
    report=evaluate([empty,sparse,conflict])
    assert report['primary']=={'n':0} and not report['direction_supported']
    assert series(head+b'2022-04-22 09:00:01,0\n')[0]['reason']=='incompatible_clock'

def test_positive_control_and_anchor():
    def data(days):
        return pd.DataFrame({'datetime':(pd.Timestamp('2020-01-01')+
            pd.to_timedelta(np.repeat(days,600)*1440+np.tile(np.arange(600),len(days)),unit='min')),
            'steps':np.tile([0]*10+[75]*10,30*len(days))}).to_csv(index=False).encode()
    d=[*range(14),*range(84,91),*range(105,112)]
    attrs,x=series(data(d))
    assert attrs['reason']=='evaluable' and attrs['span']==112
    assert np.allclose(x[0],[[10,0,0],[10,0,0]])
    attrs,x=series(data(d[:-1]+[112]))
    assert attrs['reason']=='days' and x is None

def test_zip_member_crc_guards():
    buf=io.BytesIO()
    payload=b'datetime,steps\n'
    with zipfile.ZipFile(buf,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('sensor.csv',payload)
        f=z.infolist()[0]
    assert decode(f,buf.getvalue())==payload
    f.CRC^=1
    with pytest.raises(ValueError,match='integrity'):
        decode(f,buf.getvalue())

def test_eligibility_not_inferred_from_long_span():
    from codas.aou.scientific_memory import research_brief
    assert 'E01 Stanford Phase 2' in research_brief('hba1c')
    days=pd.date_range('2021-01-01',periods=115*1440,freq='min')
    buf=pd.DataFrame({'datetime':days,'steps':np.tile([5,5,70,70,70],len(days)//5)}).to_csv(index=False)
    report=evaluate([series(buf.encode())])
    assert report['span_at_least_112']==1 and report['any_600_min_day_in_first112']==1
    assert report['primary']=={'n':0}
    assert report['flow']=={'no_explicit_zero_in_window':1}
