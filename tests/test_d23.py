from scripts.aou import d23_extract as q
import pytest
def test_sql():
    d='proj.C2025Q4R6'
    s=q.sql(d)
    assert len(q.PREV)==15 and len(q.validate(s,d,q.ALLOW))==10
    assert s.count(q.SPLIT)==6 and 'gap>=36' in s and 'BETWEEN 1 AND 35' in s
    assert 'min_heart_rate' not in s and '751-8' in s and '731-0' in s
    with pytest.raises(ValueError):q.validate(s.replace(q.SPLIT,'true',1),d,q.ALLOW)
