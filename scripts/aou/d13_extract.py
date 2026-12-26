"""D13 post-stay contrasts in original A only. Stage defaults to dry-run with CDR schema checks."""
import json,os,re,sys,hashlib,fcntl
from pathlib import Path
if __package__:
    from .d02_cost import OUT,ROOT,validate,budget,digest,LIMIT,TIB,DiscoveryOnlyPolicy,DiscoveryInputManifest,write
else:
    from d02_cost import OUT,ROOT,validate,budget,digest,LIMIT,TIB,DiscoveryOnlyPolicy,DiscoveryInputManifest,write
from scripts.aou.v104_live import source
COLS={'visit_occurrence':'visit_concept_id,visit_start_date,visit_end_date',
      'activity_summary':'date,steps,lightly_active_minutes,fairly_active_minutes,very_active_minutes',
      'heart_rate_summary':'date,zone_name,minute_in_zone'}
def sql(d):
    def src(table): return source(d,table,COLS[table])
    return f"""WITH codes AS (
        SELECT concept_id FROM `{d}.concept` WHERE domain_id='Visit' AND standard_concept='S'
         AND ((concept_id=262 AND lower(concept_name)='emergency room and inpatient visit')
           OR (concept_id=9201 AND lower(concept_name)='inpatient visit'))),
    records AS (
        SELECT person_id,visit_start_date dt,MAX(visit_end_date) finish
        FROM {src('visit_occurrence')} WHERE visit_concept_id IN (SELECT concept_id FROM codes)
          AND visit_end_date>=visit_start_date GROUP BY 1,2),
    overlap_scan AS (
        SELECT *,MAX(finish) OVER(PARTITION BY person_id ORDER BY dt
          ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) prior_end FROM records),
    tagged AS (
        SELECT *,SUM(IF(dt<=prior_end,0,1)) OVER(PARTITION BY person_id ORDER BY dt) episode
        FROM overlap_scan),
    episodes AS (
        SELECT person_id,episode,min(dt) adm,max(finish) disch FROM tagged GROUP BY 1,2),
    seq AS (
        SELECT *,lag(disch) OVER(PARTITION BY person_id ORDER BY adm) prev,
        lead(adm) OVER(PARTITION BY person_id ORDER BY adm) nxt FROM episodes),
    act AS (
        SELECT person_id,date day0,avg(steps) st,count(*) copies,avg(lightly_active_minutes) lt,
          avg(fairly_active_minutes+very_active_minutes) mv
        FROM {src('activity_summary')} GROUP BY 1,2),
    hist AS (SELECT person_id,min(day0) firstday FROM act WHERE copies=1 AND st BETWEEN 100 AND 45000 GROUP BY 1),
    anchors AS (
        SELECT person_id,adm,disch,IF(date_diff(nxt,disch,DAY)<=35,1,0) again,
          date_diff(disch,adm,DAY) duration FROM seq JOIN hist USING(person_id)
        WHERE date_diff(adm,firstday,DAY)>=63 AND date_diff(disch,adm,DAY) BETWEEN 1 AND 30
          AND (prev IS NULL OR date_diff(adm,prev,DAY)>63)
        QUALIFY row_number() OVER(PARTITION BY person_id ORDER BY adm)=1),
    zones AS (
        SELECT person_id,date day0,zone_name,count(*) k,
          avg(IF(minute_in_zone BETWEEN 0 AND 1440,minute_in_zone,NULL)) mins
        FROM {src('heart_rate_summary')}
        WHERE zone_name IN ('Out of Range','Fat Burn','Cardio','Peak') GROUP BY 1,2,3),
    pulse AS (SELECT person_id,day0,sum(mins) wear,count(mins) nz,max(k) dup FROM zones GROUP BY 1,2),
    daily AS (SELECT person_id,day0,st,copies,lt,mv,wear,nz,dup FROM act LEFT JOIN pulse USING(person_id,day0))
    SELECT FARM_FINGERPRINT(CONCAT('D04:',CAST(anchors.person_id AS STRING))) pid,again,duration,
        (SELECT count(*) FROM codes) nc,
        TO_JSON_STRING(array_agg(struct(IF(day0<adm,date_diff(day0,adm,DAY),date_diff(day0,disch,DAY))
          AS rel,st,copies,lt,mv,wear,nz,dup))) days_json
    FROM anchors LEFT JOIN daily ON anchors.person_id=daily.person_id
      AND (date_diff(day0,adm,DAY) BETWEEN -63 AND -57 OR date_diff(day0,adm,DAY) BETWEEN -35 AND -29
         OR date_diff(day0,disch,DAY) BETWEEN 1 AND 7 OR date_diff(day0,disch,DAY) BETWEEN 29 AND 35)
    GROUP BY 1,2,3"""
def consume(rows):
    import pandas as pd
    p=pd.DataFrame.from_records([dict(r.items()) for r in rows])
    if (len(p)!=rows.total_rows or p.empty or not p.nc.eq(2).all() or not p.pid.is_unique
        or p.pid.isna().any() or p.pid.dtype.kind!='i' or not p.duration.between(1,30).all() or not p.again.isin([0,1]).all()):
        raise ValueError('schema or codes')
    folder=OUT/'stay13'
    folder.mkdir(exist_ok=False)
    meta={}
    for name,mask in [('dev',p.pid.mod(10)<7),('reserved',p.pid.mod(10)>=7)]:
        f=folder/(name+'.csv')
        p.loc[mask].to_csv(f,index=False)
        meta[name]=digest(f)
    meta.update(source=digest(OUT/'stay13.sql'),code=digest(Path(__file__)))
    write(folder/'qc.json',meta)
    print('D13_ACQUIRED')
def execute(paid=False):
    stage,builder='stay13',sql
    from google.cloud import bigquery as b
    os.umask(0o077)
    if digest(Path(__file__).with_name('d02_cost.py'))!='19218dd266f22e8f63454985ca568ba05248956c3e184992a1927927ff342b0a':
        raise ValueError('budget module')
    d=os.environ['WORKSPACE_CDR']
    query=builder(d)
    refs=validate(query,d)
    old=json.loads((ROOT/'costs.json').read_text())
    if sum(r['billed'] for r in old.values())+LIMIT>int(40*TIB/6.25): raise ValueError('overall cap')
    OUT.mkdir(mode=0o700,exist_ok=True)
    client=b.Client(project=os.environ['GOOGLE_PROJECT'],location='us-central1')
    for name,cols in COLS.items():
        present={f.name for f in client.get_table(d+'.'+name).schema}
        if set(['person_id',*cols.split(',')])-present: raise ValueError('missing columns')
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
        if not {'screen','panel','events08','rx11'} <= set(db) or set(db)-{'screen','panel','events08','rx11',stage}:
            raise ValueError('missing or unknown cost receipt')
        if not all(db[k]['complete'] and 0<=db[k]['billed']<=db[k]['cap'] for k in ['screen','panel','events08','rx11']):
            raise ValueError('previous job')
        if stage not in db:
            est=client.query(query,job_config=b.QueryJobConfig(dry_run=True,use_query_cache=False,query_parameters=params)).total_bytes_processed
            cap=budget(est,db,stage)
            if cap>int(.25*TIB/6.25):raise ValueError('study cap')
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
        consume(rows)
        db[stage]['complete']=True
        write(f,db)
if __name__=='__main__':execute(sys.argv[1:]==['--paid'])
