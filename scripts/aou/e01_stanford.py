"""Local-only external-source measurement check. No participant export.
Stanford phase 2 public data, Alavi et al., doi:10.1038/s41591-021-01593-2.
Stream only native Fitbit ST members, no extraction to disk or cohort linkage.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import io
import json
import re
import struct
import threading
import time
import zipfile
import zlib
import numpy as np
import pandas as pd
import requests
from scripts.aou.v104_order import pool,summarize

URL=('https://storage.googleapis.com/gbsc-gcp-project-ipop_public/'
     'COVID-19-Phase2/COVID-19-Phase2-Wearables.zip')
SIZE=5537624129
MD5='GcW5agCBOE7a4+Lhj+i/NA=='
TAIL=1400000
THREAD=threading.local()
PATTERN=r'COVID-19-Phase2-Wearables/[^/]+/Orig_Fitbit_ST\.csv'

def fetch(start,end):
    """Only the published anonymous object. Check version on every range."""
    if not 0<=start<=end<SIZE:
        raise ValueError('range outside object')
    if not hasattr(THREAD,'session'):
        THREAD.session=requests.Session()
        THREAD.session.trust_env=False
    for attempt in range(5):
        try:
            with THREAD.session.get(URL,headers={'Range':f'bytes={start}-{end}'},
                     stream=True,timeout=(12,60),allow_redirects=False) as r:
                if r.status_code in (429,500,502,503,504):
                    raise requests.ConnectionError()
                if (r.status_code!=206 or 'md5='+MD5 not in r.headers.get('x-goog-hash','')
                        or r.headers.get('Content-Range')!=f'bytes {start}-{end}/{SIZE}'):
                    raise ValueError('archive version or range mismatch')
                raw=r.content
                if len(raw)==end-start+1:
                    return raw
        except requests.RequestException:
            pass
        time.sleep(2**attempt)
    raise RuntimeError('public source unavailable')

class ZipTail(io.BytesIO):
    """Keep absolute archive offsets visible to the ZIP64 directory parser."""
    def tell(self):
        return super().tell()+SIZE-TAIL
    def seek(self,offset,whence=0):
        if whence==0:
            offset-=SIZE-TAIL
        return super().seek(offset,whence)+SIZE-TAIL

def directory():
    with zipfile.ZipFile(ZipTail(fetch(SIZE-TAIL,SIZE-1))) as z:
        all_files=z.infolist()
        series=[f for f in all_files if re.fullmatch(PATTERN,f.filename)]
        if (len(series)!=1027 or len(set(f.filename.split('/')[1] for f in series))!=len(series)
                or sum(f.compress_size for f in series)!=145695990):
            raise ValueError('unexpected Fitbit directory structure')
        starts=sorted(f.header_offset for f in all_files)
        ends=dict(zip(starts,starts[1:]+[z.start_dir]))
        for f in series:
            s=f.header_offset
            if not 30<=ends[s]-s-f.compress_size<=4096 or not 0<=f.file_size<2**29:
                raise ValueError('unexpected member size')
            yield f,s,ends[s]-1

def decode(f,data):
    h=struct.unpack_from('<4s5H3I2H',data)
    if (h[0]!=b'PK\x03\x04' or h[3]!=8 or data[30:30+h[9]]!=f.filename.encode()
            or f.compress_type!=8 or h[2]&1):
        raise ValueError('unexpected zip member')
    offset=30+h[9]+h[10]
    d=zlib.decompressobj(-15)
    v=d.decompress(data[offset:offset+f.compress_size],f.file_size+1)
    if not d.eof or len(v)!=f.file_size or zlib.crc32(v)!=f.CRC:
        raise ValueError('member integrity')
    return v

def series(data):
    if not data.strip():
        return dict(reason='empty'),None
    a=pd.read_csv(io.BytesIO(data),skip_blank_lines=True)
    if not len(a):
        return dict(reason='empty'),None
    if list(a.columns)!=['datetime','steps']:
        return dict(reason='incompatible_columns'),None
    dt=pd.to_datetime(a.datetime,format='%Y-%m-%d %H:%M:%S',errors='coerce')
    if dt.isna().any() or (dt.dt.second!=0).any() or (dt!=dt.dt.floor('min')).any():
        return dict(reason='incompatible_clock'),None
    values=pd.to_numeric(a.steps,errors='coerce').to_numpy(float)
    bad=(~np.isfinite(values))|(values<0)|(values>250)|(np.floor(values)!=values)
    day0=dt.min().normalize()
    span=(dt.max().normalize()-day0).days+1
    t=((dt-day0).dt.total_seconds().to_numpy()/60).astype(np.int64)
    w=t<112*1440
    out=dict(span=span,rows=len(values),zeros=int((values==0).sum()),invalid=int(bad.sum()))
    v=np.where(bad,254,values).astype(np.uint8)[w]
    t=t[w]
    mask=np.full(112*1440,255,dtype=np.uint8)
    # Sort by time with conflicting duplicates excluded, identical values retained once.
    ix=np.argsort(t,kind='stable')
    t,v=t[ix],v[ix]
    unique,first=np.unique(t,return_index=True)
    conflict=np.minimum.reduceat(v,first)!=np.maximum.reduceat(v,first)
    keep=(v[first]!=254)&(~conflict)
    mask[unique[keep]]=v[first][keep]
    s=mask.reshape(112,1440)
    out.update(duplicates=len(t)-len(unique),conflicts=int(conflict.sum()),
               zero112=int((s==0).sum()),max_minutes=int((s<255).sum(1).max()))
    if not out['zeros'] or not out['zero112']:
        return dict(out,reason='no_explicit_zero_in_window'),None
    volume=np.where(s==255,0,s).sum(1)
    days=((s<255).sum(1)>=600)&(volume>=100)&(volume<=45000)
    if days.reshape(2,56).sum(1).min()<14:
        return dict(out,reason='days'),None
    x,full=pool(s)
    if not np.isfinite(full):
        return dict(out,reason='full_h2'),None
    if not np.isfinite(x[0]).all():
        return dict(out,reason='split'),None
    return dict(out,reason='evaluable'),x

def member(item):
    f,start,end=item
    return series(decode(f,fetch(start,end)))

def evaluate(stream):
    tally=Counter()
    total=Counter()
    spans=[]
    max_min=[]
    scores=[]
    complete=[]
    for o,v in stream:
        tally[o['reason']]+=1
        if 'span' in o:
            spans.append(o['span'])
            max_min.append(o['max_minutes'])
            for k in ('rows','zeros','invalid','zero112','duplicates','conflicts'):
                total[k]+=o[k]
        if v is not None:
            scores.append(v)
            if o['span']>=112:
                complete.append(v)
    if not spans:
        raise ValueError('no parseable series')
    report=dict(series=sum(tally.values()),flow=dict(tally),counts=dict(total),
        calendar_span_quartiles=np.quantile(spans,[.25,.5,.75]).tolist(),
        span_at_least_112=int(np.sum(np.asarray(spans)>=112)),
        any_600_min_day_in_first112=int(np.sum(np.asarray(max_min)>=600)),
        primary=summarize(np.array(scores),20),through112=summarize(np.array(complete),20))
    r=report['primary'].get('chrono',{})
    gap=r.get('volume-duration')
    duration=r.get('duration')
    if duration and duration[0]>0:
        report['sb_heuristic']=round(2*duration[0]/(1+duration[0]),4)
    report['direction_supported']=bool(len(scores)>=100 and gap and gap[1]>0)
    report['clinical_claim']=False
    return report

def main():
    files=list(directory())
    with ThreadPoolExecutor(max_workers=4) as ex:
        def results():
            for i,r in enumerate(ex.map(member,files),1):
                if i%200==0:
                    import sys
                    print('verified',i,flush=True,file=sys.stderr)
                yield r
        report=evaluate(results())
    print(json.dumps(dict(study='E01',protocol='40fc241',doi='10.1038/s41591-021-01593-2',
                          archive_md5_base64=MD5,results=report),indent=2,allow_nan=False))
if __name__=='__main__':
    main()
