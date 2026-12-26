"""One scan per stream, compressed within-day minutes. Private to Workbench."""
import sys, os, hashlib, json
from pathlib import Path
import numpy as np
if __package__:
    from .v104_panel import ROOT,base,source,TOKEN,eligibility,read_panel,execute,write
else:
    from v104_panel import ROOT,base,source,TOKEN,eligibility,read_panel,execute,write

def minutes(d):
    def stream(table,col,kind,lo,hi):
        return f"""SELECT {TOKEN} pid, rel, {kind} kind, SUM(dups) dup_n, SUM(bad) bad_n,
          STRING_AGG(CODE_POINTS_TO_BYTES([DIV(tm,256),MOD(tm,256),COALESCE(val,255)]),b'') packed,
          ANY_VALUE(daily) daily
          FROM (
          SELECT m.person_id,DATE_DIFF(DATE(m.datetime),idx,DAY) rel,
              EXTRACT(HOUR FROM m.datetime)*60+EXTRACT(MINUTE FROM m.datetime) tm,
              count(*)-1 dups,countif({col} is null or {col} not between {lo} and {hi}) bad,
              CAST(ROUND(AVG(IF({col} BETWEEN {lo} AND {hi},{col},NULL))) AS INT64) val,
              ANY_VALUE(a.steps) daily
          FROM {source(d,table,"datetime,"+col[2:])} m JOIN supported u ON u.person_id=m.person_id
          LEFT JOIN activity a ON a.person_id=m.person_id AND a.day0=DATE(m.datetime)
          WHERE DATE(m.datetime)>=date_sub(idx,INTERVAL 112 DAY) AND DATE(m.datetime)<idx
          GROUP BY 1,2,3) GROUP BY 1,2"""
    return base(d)+""", supported AS (
      SELECT person_id,idx FROM eligible WHERE days_now>=30 AND days_prev>=30
    ) """+stream("heart_rate_intraday","m.heart_rate_value",0,30,220)+"""
    UNION ALL
    """+stream("steps_intraday","m.steps",1,0,250)

def decode(payload,kind):
    a=np.frombuffer(payload,dtype=np.uint8).reshape(-1,3)
    minutes=a[:,0].astype(np.int32)*256+a[:,1]
    if len(minutes)!=len(np.unique(minutes)) or minutes.max()>=1440:
        raise ValueError("bad minute key")
    v=a[:,2]
    if not (((v>=30)&(v<=220) if kind==0 else v<=250)|(v==255)).all():
        raise ValueError("invalid sensor value")
    return minutes,v

def consume(rows):
    p=eligibility(read_panel())
    ids=np.sort(p.index[p.wear_ok].to_numpy(dtype=np.int64))
    lookup={key:i for i,key in enumerate(ids)}
    data=np.lib.format.open_memmap(ROOT/'signals.npy','w+',shape=(len(ids),2,112,1440),dtype=np.uint8)
    data.fill(255)
    seen=np.zeros((len(ids),2,112),bool)
    totals=np.full((len(ids),112),np.nan)
    qc=np.zeros((2,4),np.int64)
    for n,row in enumerate(rows,1):
        i=lookup[row.pid]
        k=row.kind
        j=row.rel+112
        if not 0<=j<112 or k not in (0,1) or seen[i,k,j]:
            raise ValueError('unexpected window')
        seen[i,k,j]=True
        m,v=decode(row.packed,k)
        data[i,k,j,m]=v
        if row.daily is not None:
            totals[i,j]=float(row.daily)
        qc[k]+=[len(m),row.dup_n,row.bad_n,int((v==255).sum())]
        if n%25000==0:
            print("streaming",n,flush=True)
    data.flush()
    np.savez(ROOT/'keys.npz',ids=ids,totals=totals,seen=seen,qc=qc)
    if n!=rows.total_rows or not seen.any(axis=(0,2)).all():
        raise ValueError("incomplete retrieval")
    write(ROOT/'minutes_ok.json',dict(rows=n,sha=hashlib.file_digest((ROOT/'signals.npy').open('rb'),'sha256').hexdigest()
        if hasattr(hashlib,'file_digest') else hashlib.sha256((ROOT/'signals.npy').read_bytes()).hexdigest(),
        key_sha=hashlib.sha256((ROOT/'keys.npz').read_bytes()).hexdigest()))
    print("MINUTES_OK")

if __name__=="__main__":
    read_panel()
    if (ROOT/'minutes_ok.json').exists():
        raise SystemExit('already complete')
    execute('minutes',minutes,consume,paid=sys.argv[1:]==['--paid'])
