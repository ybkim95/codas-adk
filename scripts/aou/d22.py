"""D22 activity and zone schema and budget."""
import json,os,re,sys,hashlib,fcntl
from pathlib import Path
if __package__:
    from .d02_cost import OUT,ROOT,budget,digest,LIMIT,TIB,DiscoveryOnlyPolicy,DiscoveryInputManifest,write,SPLIT
    from .discovery_schema import require_scalar_fields
else:
    from d02_cost import OUT,ROOT,budget,digest,LIMIT,TIB,DiscoveryOnlyPolicy,DiscoveryInputManifest,write,SPLIT
    from discovery_schema import require_scalar_fields
ALLOW={'activity_summary':'date,steps,lightly_active_minutes,fairly_active_minutes,very_active_minutes',
       'heart_rate_summary':'date,zone_name,minute_in_zone,min_heart_rate,max_heart_rate'}
def source(d,table):
    return f"(SELECT person_id,{ALLOW[table]} FROM `{d}.{table}` WHERE {SPLIT})"
def validate(query,d,cols):
    refs=re.findall(r'`([^`]+)`',query)
    if not re.fullmatch(r'[\w-]+\.C2025Q4R6',d) or not refs or not query.lower().startswith('with ') or ';' in query:
        raise ValueError('scope')
    if set(cols)-set(ALLOW) or any(cols[k]!=ALLOW[k] for k in cols):raise ValueError('fields')
    required={d+'.'+k for k in cols}
    if set(refs)-{d+'.concept'}!=required:raise ValueError('sources')
    for k in cols:
        if query.count(source(d,k))!=refs.count(d+'.'+k):raise ValueError('scope or partition')
    return refs
PREV={'screen','panel','events08','rx11','stay13','adm15','hb16','map17','function17','survey17','map18','mood18','map21','endo21'}
def execute(stage,builder,consume,cols,fields,paid=False):
    if stage!='zones22':raise ValueError('stage')
    previous=PREV
    from google.cloud import bigquery as b
    os.umask(0o077)
    if digest(Path(__file__).with_name('d02_cost.py'))!='19218dd266f22e8f63454985ca568ba05248956c3e184992a1927927ff342b0a':
        raise ValueError('budget module')
    d=os.environ['WORKSPACE_CDR']
    query=builder(d)
    refs=validate(query,d,cols)
    old=json.loads((ROOT/'costs.json').read_text())
    if sum(r['billed'] for r in old.values())+LIMIT>int(40*TIB/6.25): raise ValueError('overall cap')
    OUT.mkdir(mode=0o700,exist_ok=True)
    client=b.Client(project=os.environ['GOOGLE_PROJECT'],location='us-central1')
    for name,csv in cols.items():
        present={f.name for f in client.get_table(d+'.'+name).schema}
        if set(['person_id',*csv.split(',')])-present: raise ValueError('missing columns')
    print('SCHEMA_OK',flush=True)
    params=[b.ScalarQueryParameter('split_salt','INT64',0),b.ScalarQueryParameter('holdout_permille','INT64',500)]
    policy=DiscoveryOnlyPolicy(DiscoveryInputManifest(run_id='disc_'+stage,output_root=str(OUT),
        audit_log_path=str(OUT/'access_audit.jsonl'),approved_bigquery_tables=tuple(refs),
        allow_paid_bigquery=paid,max_bq_bytes_per_job=LIMIT,max_bq_bytes_per_run=LIMIT))
    policy.check_bigquery_sql(query,dry_run=True)
    f=OUT/'budget.json'
    token=hashlib.sha256(query.encode()).hexdigest()
    with (OUT/'cost.lock').open('a') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX)
        db=json.loads(f.read_text()) if f.exists() else {}
        if not previous<=set(db)<=previous|{stage}:raise ValueError('ledger')
        if not all(db[k]['complete'] and 0<=db[k]['billed']<=db[k]['cap'] for k in previous):raise ValueError('receipt')
        if stage not in db:
            dry=client.query(query,job_config=b.QueryJobConfig(dry_run=True,use_query_cache=False,query_parameters=params))
            require_scalar_fields(dry,fields)
            est=dry.total_bytes_processed
            cap=budget(est,db,stage)
            if cap>int(.2*TIB/6.25):raise ValueError('study cap')
            print('DRY',stage,round(est*6.25/TIB,5),'cap',round(cap*6.25/TIB,5),flush=True)
            if not paid: return
            policy.check_bigquery_sql(query,dry_run=False,estimated_bytes=est)
            jobid='codasD02_'+stage+'_'+token[:16]
            (OUT/(stage+'.sql')).open('x').write(query)
            db[stage]=dict(estimate=est,cap=cap,job=jobid,query=token)
            write(f,db)
            job=client.query(query,job_config=b.QueryJobConfig(maximum_bytes_billed=cap,query_parameters=params),
                job_id=jobid,job_retry=None)
        else:
            if db[stage]['query']!=token or not paid or db[stage].get('complete'): raise ValueError('no repeat')
            job=client.get_job(db[stage]['job'])
        rows=job.result()
        if job.query!=query or not 0<=job.total_bytes_billed<=db[stage]['cap']: raise ValueError('job verification')
        db[stage]['billed']=job.total_bytes_billed
        write(f,db)
        print('BILLED_USD',round(job.total_bytes_billed*6.25/TIB,6),flush=True)
        require_scalar_fields(rows,fields)
        consume(rows)
        db[stage]['complete']=True
        write(f,db)
FIELDS={'pid':{'INTEGER','INT64'},'days_json':{'STRING'}}
def sql(d):
    return f"""WITH zones AS (
     SELECT person_id,date dt,zone_name,
       avg(min_heart_rate) lo,avg(max_heart_rate) hi,
       avg(IF(minute_in_zone BETWEEN 0 AND 1440,minute_in_zone,NULL)) m,count(*) k
     FROM {source(d,'heart_rate_summary')}
     WHERE zone_name IN ('Out of Range','Fat Burn','Cardio','Peak') AND date IS NOT NULL
     GROUP BY 1,2,3),
    daily AS (
     SELECT person_id,dt,sum(m) span,
       max(IF(zone_name='Out of Range',hi,NULL)) oh,
       max(IF(zone_name='Fat Burn',lo,NULL)) f,
       max(IF(zone_name='Fat Burn',hi,NULL)) fh,
       max(IF(zone_name='Cardio',lo,NULL)) c,
       max(IF(zone_name='Cardio',hi,NULL)) ch,
       max(IF(zone_name='Peak',lo,NULL)) p,
       max(IF(zone_name='Fat Burn',m,NULL)) burn,
       max(IF(zone_name='Cardio',m,NULL)) cardio,
       max(IF(zone_name='Peak',m,NULL)) peak
     FROM zones GROUP BY 1,2 HAVING max(k)=1 AND count(m)=4),
    ordered AS (
     SELECT *,lag(dt) over w prevday,lag(f) over w f0,lag(c) over w c0,lag(p) over w p0,
       min(dt) over(partition by person_id) startday
     FROM daily WHERE f>0 AND c>f AND p>c
     WINDOW w AS (PARTITION BY person_id ORDER BY dt)),
    anchors AS (
     SELECT person_id,dt ix,f0,c0,p0 FROM ordered
     WHERE date_diff(dt,prevday,DAY)=1 AND date_diff(dt,startday,DAY)>=42
       AND f0-f IN (0,1) AND c0-c IN (0,1) AND p0-p IN (0,1)
       AND f0+c0+p0>f+c+p
     QUALIFY row_number() over(partition by person_id order by dt)=1),
    act AS (
     SELECT person_id,date dt,avg(steps) st,avg(lightly_active_minutes) lt,
       avg(fairly_active_minutes+very_active_minutes) mv
     FROM {source(d,'activity_summary')} GROUP BY 1,2 HAVING count(*)=1)
    SELECT FARM_FINGERPRINT(CONCAT('D04:',CAST(person_id AS STRING))) pid,
      to_json_string(array_agg(struct(date_diff(dt,ix,DAY) AS rel,
        f0-f AS df,c0-c AS dc,p0-p AS dp,
        f-oh AS gf,c-fh AS gc,p-ch AS gp,
        span,burn,cardio,peak,st,lt,mv) order by dt)) days_json
    FROM anchors JOIN daily USING(person_id) LEFT JOIN act USING(person_id,dt)
    WHERE date_diff(dt,ix,DAY) BETWEEN -42 AND 41 GROUP BY person_id"""
def consume(rows):
    import pandas as pd
    p=pd.DataFrame.from_records([dict(r.items()) for r in rows])
    if (len(p)!=rows.total_rows or p.empty or not p.pid.is_unique or p.pid.isna().any()
        or p.pid.dtype.kind!='i'):raise ValueError('anchors')
    folder=OUT/'zones22'
    folder.mkdir(exist_ok=False)
    meta=dict(code=digest(Path(__file__)),source=digest(OUT/'zones22.sql'))
    for key,mask in [('dev',p.pid.mod(10)<7),('reserved',p.pid.mod(10)>=7)]:
        f=folder/(key+'.csv')
        p.loc[mask].sort_values('pid').to_csv(f,index=False)
        meta[key]=digest(f)
    write(folder/'qc.json',meta)
    print('D22_ACQUIRED')
if __name__=='__main__':execute('zones22',sql,consume,ALLOW,FIELDS,sys.argv[1:]==['--paid'])
