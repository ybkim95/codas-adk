from scripts.aou import d24_extract as q
import pytest,json
def test_pair():
    d='proj.C2025Q4R6'
    s=q.sql(d)
    assert len(q.PREV)==16 and len(q.validate(s,d,q.ALLOW))==7
    assert s.count(q.SPLIT)==6 and 'rn=1' in s and 'NOT b AND NOT a2' in s
    assert 'IF(prod=207,28,21)' in s and '0001A' in s
    with pytest.raises(ValueError):q.validate(s.replace(q.SPLIT,'true',1),d,q.ALLOW)
def test_partition(tmp_path,monkeypatch):
    monkeypatch.setattr(q,'OUT',tmp_path)
    (tmp_path/'events24.sql').write_text('fixture')
    class Rows(list):
        total_rows=2
    r=Rows(dict(pid=i,prod=207,gap=28,cpt=1,cvx=0,female=1,age=33.,yr=2021,mo=2,
             days_json=json.dumps([dict(ep=k,rel=j) for k in [0,1] for j in [-6,-3,1,4,8,11]])) for i in [-1,2])
    r[0]['gap']=21
    with pytest.raises(ValueError):q.consume(r)
    r[0]['gap']=28
    q.consume(r)
    assert (tmp_path/'events24/dev.csv').read_text().splitlines()[1].startswith('2,')
    assert (tmp_path/'events24/reserved.csv').read_text().splitlines()[1].startswith('-1,')
