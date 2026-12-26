"""M01. Local external analysis only. No AoU input, uploads, linkage or individual output.
Yfantidou et al. LifeSnaps v4 https://doi.org/10.5281/zenodo.7229547 CC BY 4.0.
Usage: python -m scripts.aou.m01_lifesnaps /path/to/rais_anonymized.zip
Requires pymongo (bson), numpy, scipy, pandas. Only step records decoded.
"""
from collections import defaultdict
from datetime import date
from functools import lru_cache
import hashlib
import json
import struct
import sys
import zipfile
import numpy as np
from scripts.aou.v104_order import pool, summarize

CHECK='726afe263ab4b900a721eac19b2ca13a'
MEMBER='rais_anonymized/mongo_rais_anonymized/fitbit.bson'

def steps(f):
    import bson
    tail=b''
    length=struct.Struct('<i').unpack_from
    while buf:=f.read(2**22):
        x=tail+buf
        i=0
        while i+4<=len(x):
            size=length(x,i)[0]
            if not 5<=size<=16777216:
                raise ValueError('BSON framing')
            if i+size>len(x):
                break
            if b'\x02type\x00\x06\x00\x00\x00steps\x00' in x[i:i+size]:
                a=bson.BSON(x[i:i+size]).decode()
                if a['type']=='steps':
                    yield a['id'],a['data']['dateTime'],a['data']['value']
            i+=size
        tail=x[i:]
    if tail:
        raise ValueError('truncated BSON')

@lru_cache(maxsize=512)
def ordinal(y):
    return date.fromisoformat(y).toordinal()

def collect(records):
    traces=defaultdict(lambda:defaultdict(lambda:bytearray([255])*1440))
    n=zeros=invalid=duplicates=conflicts=0
    for subject,t,v in records:
        if len(t)!=19 or t[10] not in ('T',' ') or t[13]!=':' or t[-3:]!=':00':
            raise ValueError('incompatible timestamps')
        hr,m=int(t[11:13]),int(t[14:16])
        if not (0<=hr<24 and 0<=m<=59):
            raise ValueError('clock')
        ix=hr*60+m
        day=traces[subject][ordinal(t[:10])]
        n+=1
        try:
            value=float(v)
        except (TypeError,ValueError):
            value=-1.
        if value.is_integer() and 0<=value<=250:
            value=int(value)
            zeros+=int(value==0)
        else:
            value=254
            invalid+=1
        if day[ix]!=255:
            duplicates+=1
            if day[ix]!=value and day[ix]!=254:
                conflicts+=1
                value=254
        if day[ix]!=254:
            day[ix]=value
    if not n or not zeros:
        raise ValueError('missing steps or missing explicit zeros')
    return traces,dict(records=n,zeros=zeros,invalid=invalid,duplicate_rows=duplicates,
                       conflict_minutes=conflicts,with_steps=len(traces))

def evaluate(records):
    traces,results=collect(records)
    scores=[]
    complete=[]
    spans=[]
    daily_ok=full=0
    for days in traces.values():
        first=min(days)
        span=max(days)-first+1
        spans.append(span)
        s=np.full((112,1440),255,np.uint8)
        for day,x in days.items():
            if day-first<112:
                s[day-first]=np.frombuffer(x,dtype=np.uint8)
        s[s==254]=255
        vol=np.where(s==255,0,s).sum(1)
        ok=((s<255).sum(1)>=600)&(vol>=100)&(vol<=45000)
        daily_ok+=int(ok.reshape(2,56).sum(1).min()>=14)
        x,f=pool(s)
        if np.isfinite(f):
            full+=1
            if np.isfinite(x[0]).all():
                scores.append(x)
                if span>=112:
                    complete.append(x)
    results.update(span_quartiles=np.quantile(spans,[.25,.5,.75]).tolist(),
                   reaches_day112=int(np.sum(np.array(spans)>=112)),daily_eligible=daily_ok,
                   full_h2=full,primary=summarize(np.array(scores),20),
                   span_sensitivity=summarize(np.array(complete),20))
    return results

def main(path):
    with open(path,'rb') as f:
        h=hashlib.md5()
        while buf:=f.read(2**20):
            h.update(buf)
        if h.hexdigest()!=CHECK:
            raise ValueError('LifeSnaps version mismatch')
        f.seek(0)
        with zipfile.ZipFile(f) as archive,archive.open(MEMBER) as fp:
            result=evaluate(steps(fp))
    print(json.dumps({'source':'10.5281/zenodo.7229547','md5':CHECK,
                      'protocol':'8d3a4d5','results':result},allow_nan=False,indent=2))

if __name__=='__main__':
    main(sys.argv[1])
