"""D11 first drug record contrasts in original A only. Stage defaults to dry-run with CDR schema checks."""
import json,os,re,sys,hashlib,fcntl
from pathlib import Path
if __package__:
    from .d02_cost import OUT,ROOT,validate,budget,digest,LIMIT,TIB,DiscoveryOnlyPolicy,DiscoveryInputManifest,write
else:
    from d02_cost import OUT,ROOT,validate,budget,digest,LIMIT,TIB,DiscoveryOnlyPolicy,DiscoveryInputManifest,write
from scripts.aou.v104_live import source
COLS={'visit_occurrence':'visit_concept_id,visit_start_date,visit_end_date',
      'activity_summary':'date,steps',
      'heart_rate_summary':'date,zone_name,minute_in_zone'}
COLS['drug_exposure']='drug_concept_id,drug_exposure_start_date'
def sql(d):
    def src(table): return source(d,table,COLS[table])
    return f"""WITH codes AS (
        SELECT DISTINCT concept_code code, descendant_concept_id drug_concept_id
        FROM `{d}.concept` c JOIN `{d}.concept_ancestor` a ON a.ancestor_concept_id=c.concept_id
        WHERE vocabulary_id='ATC' AND invalid_reason IS NULL
          AND concept_code IN ('C07','C09','C07AA','C07AB','C07AG','C09AA','C09CA')),
    rx AS (
        SELECT person_id,drug_exposure_start_date dt,
            MAX(IF(code LIKE 'C07%',1,0)) b, MAX(IF(code LIKE 'C09%',1,0)) c,
            MAX(IF(length(code)=5,1,0)) plain
        FROM {src('drug_exposure')} JOIN codes USING(drug_concept_id)
        WHERE drug_exposure_start_date IS NOT NULL GROUP BY 1,2),
    firsts AS (
        SELECT person_id,MIN(dt) d0,MIN(IF(b=1,dt,NULL)) db,MIN(IF(c=1,dt,NULL)) dc
        FROM rx GROUP BY 1),
    anchors AS (
        SELECT person_id,d0,b arm,IF(date_diff(IF(b=1,dc,db),d0,DAY)<=34,1,0) mixed
        FROM firsts JOIN rx USING(person_id) WHERE dt=d0 AND b+c=1 AND plain=1),
    visits AS (
        SELECT person_id,MAX(IF(visit_start_date<=date_sub(d0,INTERVAL 365 DAY),1,0)) history,
            MAX(IF(visit_concept_id IN (262,9203,9201) AND visit_start_date<=date_add(d0,INTERVAL 7 DAY)
              AND COALESCE(visit_end_date,visit_start_date)>=date_sub(d0,INTERVAL 35 DAY),1,0)) acute
        FROM anchors LEFT JOIN {src('visit_occurrence')} USING(person_id) GROUP BY 1),
    act AS (
        SELECT person_id,date day0,avg(steps) st,count(*) copies
        FROM {src('activity_summary')} WHERE steps BETWEEN 0 AND 45000 GROUP BY 1,2),
    history_fit AS (SELECT person_id,min(day0) start_day FROM act GROUP BY 1),
    zones AS (SELECT person_id,date day0,zone_name,avg(minute_in_zone) mins,count(*) k
        FROM {src('heart_rate_summary')} WHERE minute_in_zone BETWEEN 0 AND 1440
        AND zone_name IN ('Out of Range','Fat Burn','Cardio','Peak') GROUP BY 1,2,3),
    pulse AS (SELECT person_id,day0,sum(mins) wear,sum(IF(zone_name='Out of Range',0,mins)) z,
        sum(IF(zone_name IN ('Cardio','Peak'),mins,0)) hi,count(*) nz,max(k) dup FROM zones GROUP BY 1,2),
    daily AS (SELECT person_id,day0,st,copies,wear,hi,nz,dup FROM act LEFT JOIN pulse USING(person_id,day0))
    SELECT FARM_FINGERPRINT(CONCAT('D04:',CAST(anchors.person_id AS STRING))) pid,arm,mixed,history,acute,
       (SELECT count(DISTINCT code) FROM codes) nc,
       TO_JSON_STRING(array_agg(struct(date_diff(day0,d0,DAY) AS rel,st,copies,wear,hi,nz,dup))) days_json
    FROM anchors JOIN visits USING(person_id) JOIN history_fit USING(person_id)
    LEFT JOIN daily ON anchors.person_id=daily.person_id
      AND (date_diff(day0,d0,DAY) BETWEEN -77 AND -50 OR date_diff(day0,d0,DAY) BETWEEN -35 AND -8
           OR date_diff(day0,d0,DAY) BETWEEN 7 AND 34)
    WHERE date_diff(d0,start_day,DAY)>=77 GROUP BY 1,2,3,4,5"""
def consume(rows):
    import pandas as pd
    p=pd.DataFrame.from_records([dict(r.items()) for r in rows])
    if (len(p)!=rows.total_rows or p.empty or not p.nc.eq(7).all() or not p.pid.is_unique
        or p.pid.isna().any() or p.pid.dtype.kind!='i' or set(p.arm)!={0,1}):
        raise ValueError('schema or codes')
    folder=OUT/'rx11'
    folder.mkdir(exist_ok=False)
    meta={}
    for name,mask in [('dev',p.pid.mod(10)<7),('reserved',p.pid.mod(10)>=7)]:
        f=folder/(name+'.csv')
        p.loc[mask].to_csv(f,index=False)
        meta[name]=digest(f)
    meta.update(source=digest(OUT/'rx11.sql'),code=digest(Path(__file__)))
    write(folder/'qc.json',meta)
    print('D11_ACQUIRED')
def execute(paid=False):
    stage,builder='rx11',sql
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
        if not {'screen','panel','events08'} <= set(db) or set(db)-{'screen','panel','events08',stage}:
            raise ValueError('missing or unknown cost receipt')
        if not all(db[k]['complete'] and 0<=db[k]['billed']<=db[k]['cap'] for k in ['screen','panel','events08']):
            raise ValueError('previous job')
        if stage not in db:
            est=client.query(query,job_config=b.QueryJobConfig(dry_run=True,use_query_cache=False,query_parameters=params)).total_bytes_processed
            cap=budget(est,db,stage)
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
