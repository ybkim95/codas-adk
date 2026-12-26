"""D15. Calendar-anchored 84-day blocks, no future selection or external linkage."""
import json,os,re,sys,hashlib,fcntl
from pathlib import Path
if __package__:
    from .d02_cost import OUT,ROOT,validate,budget,digest,LIMIT,TIB,DiscoveryOnlyPolicy,DiscoveryInputManifest,write
else:
    from d02_cost import OUT,ROOT,validate,budget,digest,LIMIT,TIB,DiscoveryOnlyPolicy,DiscoveryInputManifest,write
from scripts.aou.v104_live import source
COLS={'visit_occurrence':'visit_concept_id,visit_start_date,visit_end_date',
      'activity_summary':'date,steps,lightly_active_minutes,fairly_active_minutes,very_active_minutes',
      'heart_rate_summary':'date,zone_name,minute_in_zone',
      'person':'birth_datetime,sex_at_birth_concept_id',
      'measurement':'measurement_date,measurement_concept_id,unit_concept_id,value_as_number',
      'drug_exposure':'drug_exposure_start_date,drug_concept_id'}
def sql(d):
    def src(table): return source(d,table,COLS[table])
    return f"""WITH codes AS (
        SELECT concept_id FROM `{d}.concept` WHERE domain_id='Visit' AND standard_concept='S'
         AND ((concept_id=262 AND lower(concept_name)='emergency room and inpatient visit')
           OR (concept_id=9201 AND lower(concept_name)='inpatient visit'))),
    act AS (
        SELECT person_id,date dt,avg(steps) st,avg(lightly_active_minutes) lt,
          avg(fairly_active_minutes+very_active_minutes) mv
        FROM {src('activity_summary')}
        WHERE date BETWEEN '2017-01-01' AND '2023-12-31' GROUP BY 1,2 HAVING count(*)=1),
    zones AS (
        SELECT person_id,date dt,zone_name,count(*) k,
          avg(IF(minute_in_zone BETWEEN 0 AND 1440,minute_in_zone,NULL)) mins
        FROM {src('heart_rate_summary')}
        WHERE zone_name IN ('Out of Range','Fat Burn','Cardio','Peak') GROUP BY 1,2,3),
    pulse AS (SELECT person_id,dt,sum(mins) wear FROM zones GROUP BY 1,2 HAVING count(mins)=4 AND max(k)=1),
    daily AS (SELECT person_id,dt,st,lt,mv,wear,
        mod(date_diff(dt,DATE '2017-01-01',DAY),84) t
        FROM act JOIN pulse USING(person_id,dt)
        WHERE wear BETWEEN 900 AND 1440 AND st BETWEEN 100 AND 45000 AND lt>=0 AND mv>=0 AND lt+mv<=1440),
    blocks AS (SELECT person_id,date_add(dt,INTERVAL (83-t) DAY) idx,
        to_json_string(array_agg(struct(t,st,lt,mv,wear) ORDER BY t)) days_json
        FROM daily GROUP BY 1,2
        HAVING countif(t<28)>=16 AND countif(t BETWEEN 28 AND 55)>=16 AND countif(t>=56)>=16),
    anchors AS (
        SELECT person_id,idx,days_json,date_diff(idx,DATE(birth_datetime),DAY)/365.25 age,
          CASE sex_at_birth_concept_id WHEN 45878463 THEN 1 WHEN 45880669 THEN 0 END female
        FROM blocks JOIN {src('person')} USING(person_id)
        WHERE idx<=DATE '2023-12-31' AND date_diff(idx,DATE(birth_datetime),DAY)/365.25 BETWEEN 18 AND 88
        QUALIFY row_number() OVER(PARTITION BY person_id ORDER BY idx)=1),
    v AS (SELECT person_id,date_diff(visit_start_date,idx,DAY) r,
          visit_concept_id IN (SELECT concept_id FROM codes) ip,visit_concept_id=9203 ed,
          visit_end_date>visit_start_date overnight
        FROM anchors JOIN {src('visit_occurrence')} USING(person_id)
        WHERE date_diff(visit_start_date,idx,DAY) BETWEEN -364 AND 365),
    visits AS (SELECT person_id,count(distinct IF(r<=0,r,NULL)) vis,
          count(distinct IF(r BETWEEN -83 AND 0,r,NULL)) recent,
          count(distinct IF(r<=0 AND ip,r,NULL)) hosp,count(distinct IF(r<=0 AND ed,r,NULL)) edays,
          -max(IF(r<=0,r,NULL)) gap,
          max(IF(r>0 AND ip AND overnight,1,0)) y,
          max(IF(r>30 AND ip AND overnight,1,0)) lagged,
          max(IF(r>0 AND ip,1,0)) broad,
          max(IF(r>182,1,0)) late,
          max(IF(r>0 AND NOT ip AND NOT ed,1,0)) contact
        FROM v GROUP BY 1 HAVING vis>=2 AND countif(ip AND r BETWEEN -13 AND 0)=0),
    bmi AS (SELECT person_id,array_agg(b ORDER BY md DESC LIMIT 1)[offset(0)] bmi FROM (
      SELECT person_id,measurement_date md,avg(value_as_number) b FROM anchors JOIN {src('measurement')} USING(person_id)
      WHERE measurement_concept_id=3038553 AND unit_concept_id=9531 AND value_as_number BETWEEN 12 AND 80
        AND date_diff(idx,measurement_date,DAY) BETWEEN 0 AND 364 GROUP BY 1,2) GROUP BY 1),
    meds AS (SELECT person_id,count(distinct drug_concept_id) rx
        FROM anchors JOIN {src('drug_exposure')} USING(person_id)
        WHERE drug_concept_id>0 AND date_diff(idx,drug_exposure_start_date,DAY) BETWEEN 0 AND 364 GROUP BY 1)
    SELECT FARM_FINGERPRINT(CONCAT('D04:',CAST(person_id AS STRING))) pid,
       extract(year from idx) yr,extract(month from idx) mo,age,female,bmi,coalesce(rx,0) rx,
       vis,recent,hosp,edays,gap,days_json,y,lagged,broad,late,contact,
       (SELECT count(*) FROM codes) nc,(SELECT count(*) FROM anchors) na
    FROM anchors JOIN visits USING(person_id) LEFT JOIN bmi USING(person_id) LEFT JOIN meds USING(person_id)"""
def consume(rows):
    import pandas as pd
    p=pd.DataFrame.from_records([dict(r.items()) for r in rows])
    if (len(p)!=rows.total_rows or p.empty or not p.nc.eq(2).all() or not p.pid.is_unique
        or p.pid.isna().any() or p.pid.dtype.kind!='i' or not p.vis.ge(2).all() or not p.y.isin([0,1]).all()
        or not (p.lagged<=p.y).all() or not (p.broad>=p.y).all() or not p.yr.between(2017,2023).all()):
        raise ValueError('schema or codes')
    folder=OUT/'adm15'
    folder.mkdir(exist_ok=False)
    meta={}
    for name,mask in [('dev',p.pid.mod(10)<7),('reserved',p.pid.mod(10)>=7)]:
        f=folder/(name+'.csv')
        p.loc[mask].to_csv(f,index=False)
        meta[name]=digest(f)
    meta.update(source=digest(OUT/'adm15.sql'),code=digest(Path(__file__)))
    write(folder/'qc.json',meta)
    print('D15_ACQUIRED')
def execute(paid=False):
    stage,builder='adm15',sql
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
        if not {'screen','panel','events08','rx11','stay13'} <= set(db) or set(db)-{'screen','panel','events08','rx11','stay13',stage}:
            raise ValueError('missing or unknown cost receipt')
        if not all(db[k]['complete'] and 0<=db[k]['billed']<=db[k]['cap'] for k in ['screen','panel','events08','rx11','stay13']):
            raise ValueError('previous job')
        if stage not in db:
            est=client.query(query,job_config=b.QueryJobConfig(dry_run=True,use_query_cache=False,query_parameters=params)).total_bytes_processed
            cap=budget(est,db,stage)
            if cap>int(.50*TIB/6.25):raise ValueError('study cap')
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
