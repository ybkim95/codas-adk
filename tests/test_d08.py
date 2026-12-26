import pytest
from scripts.aou.d08_extract import sql,validate,budget,TIB,LIMIT
from scripts.aou.v104_live import SPLIT
def test_isolated_source():
    d='demo.C2025Q4R6'
    text=sql(d)
    assert len(validate(text,d))==4 and text.count('WHERE '+SPLIT)==3
    assert 'BETWEEN 1 AND 120' in text and 'BETWEEN 70 AND 365' in text
    assert 'anchors.person_id' in text and 'min(dt)' in text
    with pytest.raises(ValueError):validate(text.replace(SPLIT,'1=1',1),d)
def test_common_ledger():
    cost={'panel':dict(cap=LIMIT-30000000)}
    with pytest.raises(ValueError):budget(30000001,cost,'events08')
    with pytest.raises(ValueError):budget(TIB,{},'events08')
    with pytest.raises(ValueError):budget(10000,{'events08':dict(cap=100000)},'events08')
