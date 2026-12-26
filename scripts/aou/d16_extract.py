"""D16 paired laboratory and sensor study. Explicit projected scalar output."""
import json,os,re,sys,hashlib,fcntl
from pathlib import Path
if __package__:
    from .d02_cost import OUT,ROOT,validate,budget,digest,LIMIT,TIB,DiscoveryOnlyPolicy,DiscoveryInputManifest,write
else:
    from d02_cost import OUT,ROOT,validate,budget,digest,LIMIT,TIB,DiscoveryOnlyPolicy,DiscoveryInputManifest,write
from scripts.aou.v104_live import source
if __package__:from .discovery_schema import require_scalar_fields
else:from discovery_schema import require_scalar_fields
COLS={'visit_occurrence':'visit_concept_id,visit_start_date,visit_end_date',
      'activity_summary':'date,steps,lightly_active_minutes,fairly_active_minutes,very_active_minutes',
      'heart_rate_summary':'date,zone_name,minute_in_zone',
      'person':'birth_datetime,sex_at_birth_concept_id',
      'measurement':'measurement_date,measurement_concept_id,unit_concept_id,value_as_number',
      'drug_exposure':'drug_exposure_start_date,drug_concept_id'}
FIELDS={k:{'INTEGER','INT64'} for k in 'pid female gap acute beta ambiguous checks'.split()}
FIELDS.update({k:{'FLOAT','FLOAT64'} for k in 'age h0 h1'.split()},days_json={'STRING'})
def sql(d):
    def src(table):return source(d,table,COLS[table])
    return f"""WITH codes AS (
        SELECT c.concept_id cid,u.concept_id uid FROM `{d}.concept` c CROSS JOIN `{d}.concept` u
        WHERE c.vocabulary_id='LOINC' AND c.domain_id='Measurement' AND c.standard_concept='S'
          AND c.concept_code='718-7' AND u.vocabulary_id='UCUM' AND u.concept_code='g/L'),
    drugs AS (
        SELECT DISTINCT descendant_concept_id did FROM `{d}.concept` c JOIN `{d}.concept_ancestor` a
        ON a.ancestor_concept_id=c.concept_id WHERE c.vocabulary_id='ATC' AND c.concept_code='C07'
          AND c.invalid_reason IS NULL),
    acts AS (
        SELECT person_id,date dt,avg(steps) st,avg(lightly_active_minutes) lt,
          avg(fairly_active_minutes+very_active_minutes) mv,count(*) copies
        FROM {src('activity_summary')} GROUP BY 1,2),
    startday AS (
        SELECT person_id,min(dt) firstday FROM acts WHERE copies=1 AND st BETWEEN 100 AND 45000 GROUP BY 1),
    labs AS (
        SELECT person_id,measurement_date dt,avg(cast(value_as_number as FLOAT64)) hb,
        max(value_as_number)-min(value_as_number) spread
        FROM {src('measurement')} JOIN codes ON measurement_concept_id=cid AND unit_concept_id=uid
        WHERE measurement_date IS NOT NULL GROUP BY 1,2
        HAVING min(value_as_number)>=40 AND max(value_as_number)<=220 AND count(value_as_number)=count(*)),
    firstlab AS (
        SELECT person_id,dt d0,hb h0,spread sd0,
          date_diff(dt,DATE(birth_datetime),DAY)/365.25 age,
          CASE sex_at_birth_concept_id WHEN 45878463 THEN 1 WHEN 45880669 THEN 0 END female
        FROM labs JOIN startday USING(person_id) JOIN {src('person')} USING(person_id)
        WHERE date_diff(dt,firstday,DAY)>=42 AND dt<=DATE '2023-06-30'
          AND date_diff(dt,DATE(birth_datetime),DAY)/365.25 BETWEEN 18 AND 88
        QUALIFY row_number() OVER(PARTITION BY person_id ORDER BY dt)=1),
    anchors AS (
        SELECT f.*,l.dt d1,l.hb h1,IF(sd0>10 OR l.spread>10,1,0) ambiguous
        FROM firstlab f LEFT JOIN labs l ON f.person_id=l.person_id AND date_diff(l.dt,d0,DAY) BETWEEN 90 AND 540
        QUALIFY row_number() OVER(PARTITION BY f.person_id ORDER BY l.dt)=1),
    emergency AS (
        SELECT DISTINCT a.person_id FROM anchors a JOIN {src('visit_occurrence')} v USING(person_id)
        WHERE visit_concept_id IN (262,9201,9203) AND
          ((visit_start_date<=d0 AND COALESCE(visit_end_date,visit_start_date)>=date_sub(d0,INTERVAL 42 DAY))
           OR (visit_start_date<=d1 AND COALESCE(visit_end_date,visit_start_date)>=date_sub(d1,INTERVAL 42 DAY)))),
    meds AS (
        SELECT DISTINCT a.person_id FROM anchors a JOIN {src('drug_exposure')} m USING(person_id)
          JOIN drugs ON drug_concept_id=did
        WHERE date_diff(d0,drug_exposure_start_date,DAY) BETWEEN 1 AND 180
           OR date_diff(d1,drug_exposure_start_date,DAY) BETWEEN 1 AND 180),
    zones AS (
        SELECT person_id,date dt,zone_name,count(*) k,
          avg(IF(minute_in_zone BETWEEN 0 AND 1440,minute_in_zone,NULL)) mins
        FROM {src('heart_rate_summary')}
        WHERE zone_name IN ('Out of Range','Fat Burn','Cardio','Peak') GROUP BY 1,2,3),
    pulse AS (
        SELECT person_id,dt,sum(mins) wear,sum(IF(zone_name='Fat Burn',mins,0)) burn,
          sum(IF(zone_name IN ('Cardio','Peak'),mins,0)) upper_m
        FROM zones GROUP BY 1,2 HAVING count(mins)=4 AND max(k)=1),
    daily AS (
        SELECT person_id,dt,st,lt,mv,wear,burn,upper_m FROM acts JOIN pulse USING(person_id,dt)
        WHERE copies=1 AND wear BETWEEN 900 AND 1440 AND st BETWEEN 100 AND 45000
          AND lt>=0 AND mv>=0 AND lt+mv<=1440),
    windows AS (
        SELECT a.person_id,to_json_string(array_agg(struct(IF(dt<d0,0,1) AS idx,
             date_diff(IF(dt<d0,d0,d1),dt,DAY) AS lagday,st,lt,mv,wear,burn,upper_m))) days_json
        FROM anchors a JOIN daily s ON a.person_id=s.person_id
        AND (date_diff(d0,dt,DAY) BETWEEN 1 AND 42 OR date_diff(d1,dt,DAY) BETWEEN 1 AND 42)
        WHERE date_diff(IF(dt<d0,d0,d1),dt,DAY) NOT BETWEEN 15 AND 28 GROUP BY 1)
    SELECT FARM_FINGERPRINT(CONCAT('D04:',CAST(a.person_id AS STRING))) pid,
        a.age,a.female,a.h0,a.h1,date_diff(a.d1,a.d0,DAY) gap,a.ambiguous,
        IF(e.person_id IS NULL,0,1) acute,IF(m.person_id IS NULL,0,1) beta,
        IF((SELECT count(*) FROM codes)=1 AND (SELECT count(*) FROM drugs)>0,1,0) checks,
        coalesce(w.days_json,'[]') days_json
    FROM anchors a LEFT JOIN emergency e USING(person_id) LEFT JOIN meds m USING(person_id)
      LEFT JOIN windows w USING(person_id)"""
def consume(rows):
    import pandas as pd
    require_scalar_fields(rows,FIELDS)
    p=pd.DataFrame.from_records([dict(r.items()) for r in rows])
    if (len(p)!=rows.total_rows or p.empty or not p.checks.eq(1).all() or not p.pid.is_unique
        or p.pid.isna().any() or p.pid.dtype.kind!='i' or not p.h0.between(40,220).all()
        or not p.h1.isna().equals(p.gap.isna()) or not p.gap.dropna().between(90,540).all()
        or not p.h1.dropna().between(40,220).all()):raise ValueError('laboratory timeline')
    folder=OUT/'hb16'
    folder.mkdir(exist_ok=False)
    meta={}
    for name,mask in [('dev',p.pid.mod(10)<7),('reserved',p.pid.mod(10)>=7)]:
        f=folder/(name+'.csv')
        p.loc[mask].to_csv(f,index=False)
        meta[name]=digest(f)
    meta.update(source=digest(OUT/'hb16.sql'),code=digest(Path(__file__)))
    write(folder/'qc.json',meta)
    print('D16_ACQUIRED')
def execute(paid=False):
    stage,builder='hb16',sql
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
        if not {'screen','panel','events08','rx11','stay13','adm15'} <= set(db) or set(db)-{'screen','panel','events08','rx11','stay13','adm15',stage}:
            raise ValueError('missing or unknown cost receipt')
        if not all(db[k]['complete'] and 0<=db[k]['billed']<=db[k]['cap'] for k in ['screen','panel','events08','rx11','stay13','adm15']):
            raise ValueError('previous job')
        if stage not in db:
            dry=client.query(query,job_config=b.QueryJobConfig(dry_run=True,use_query_cache=False,query_parameters=params))
            require_scalar_fields(dry,FIELDS)
            est=dry.total_bytes_processed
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
