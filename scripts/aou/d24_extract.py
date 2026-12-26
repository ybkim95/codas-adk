"""D24 paired event and activity schema and budget."""
import json,os,re,sys,hashlib,fcntl
from pathlib import Path
if __package__:
    from .d02_cost import OUT,ROOT,budget,digest,LIMIT,TIB,DiscoveryOnlyPolicy,DiscoveryInputManifest,write,SPLIT
    from .discovery_schema import require_scalar_fields
else:
    from d02_cost import OUT,ROOT,budget,digest,LIMIT,TIB,DiscoveryOnlyPolicy,DiscoveryInputManifest,write,SPLIT
    from discovery_schema import require_scalar_fields
ALLOW={'activity_summary':'date,steps,lightly_active_minutes,fairly_active_minutes,very_active_minutes',
       'heart_rate_summary':'date,zone_name,minute_in_zone',
       'drug_exposure':'drug_exposure_start_date,drug_concept_id,drug_source_concept_id',
       'procedure_occurrence':'procedure_date,procedure_concept_id,procedure_source_concept_id',
       'person':'birth_datetime,sex_at_birth_concept_id',
       'sleep_daily_summary':'sleep_date,minute_asleep,minute_in_bed,is_main_sleep'}
def source(d,table):
    return f"(SELECT person_id,{ALLOW[table]} FROM `{d}.{table}` WHERE {SPLIT})"
def validate(query,d,cols):
    refs=re.findall(r'`([^`]+)`',query)
    if not re.fullmatch(r'[\w-]+\.C2025Q4R6',d) or not refs or not query.lower().startswith('with ') or ';' in query:
        raise ValueError('scope')
    if set(cols)-set(ALLOW) or any(cols[k]!=ALLOW[k] for k in cols):raise ValueError('fields')
    required={d+'.'+k for k in cols}
    if set(refs)-{d+'.concept',d+'.concept_ancestor'}!=required:raise ValueError('sources')
    for k in cols:
        if query.count(source(d,k))!=refs.count(d+'.'+k):raise ValueError('scope or partition')
    return refs
PREV={'screen','panel','events08','rx11','stay13','adm15','hb16','map17','function17','survey17','map18','mood18','map21','endo21','zones22','cbc23'}
def execute(stage,builder,consume,cols,fields,paid=False):
    if stage!='events24':raise ValueError('stage')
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
            if cap>int(.30*TIB/6.25):raise ValueError('study cap')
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
I={'INTEGER','INT64'}
FIELDS={k:I for k in 'pid prod gap cpt cvx female yr mo'.split()}
FIELDS.update(age={'FLOAT','FLOAT64'},days_json={'STRING'})
def sql(d):
    def src(k):return source(d,k)
    return f"""WITH labels AS (
      SELECT concept_id,IF(concept_code IN ('207','0011A','0012A'),207,208) prod,
        CASE WHEN vocabulary_id='CVX' THEN 0 WHEN concept_code IN ('0011A','0001A') THEN 1 ELSE 2 END dose
      FROM `{d}.concept`
      WHERE (vocabulary_id='CVX' AND concept_code IN ('207','208')) OR
        (vocabulary_id='CPT4' AND concept_code IN ('0001A','0002A','0011A','0012A'))),
    events AS (
      SELECT person_id,drug_exposure_start_date dt,prod,dose FROM {src('drug_exposure')}
      CROSS JOIN UNNEST([drug_concept_id,drug_source_concept_id]) cid
      JOIN labels ON concept_id=cid WHERE dose=0 AND drug_exposure_start_date IS NOT NULL
      UNION ALL
      SELECT person_id,procedure_date dt,prod,dose FROM {src('procedure_occurrence')}
      CROSS JOIN UNNEST([procedure_concept_id,procedure_source_concept_id]) cid
      JOIN labels ON concept_id=cid WHERE dose>0 AND procedure_date IS NOT NULL),
    days AS (
      SELECT person_id,dt,min(prod) prod,count(distinct prod) kinds,
        countif(dose=0)>0 v,countif(dose=1)>0 a,countif(dose=2)>0 b
      FROM events GROUP BY 1,2),
    seq AS (
      SELECT *,lead(dt) over w dt2,lead(prod) over w prod2,lead(kinds) over w kinds2,
        lead(v) over w v2,lead(a) over w a2,lead(b) over w b2,row_number() over w rn
      FROM days WINDOW w AS (PARTITION BY person_id ORDER BY dt)),
    chosen AS (
      SELECT FARM_FINGERPRINT(CONCAT('D04:',CAST(person_id AS STRING))) pid,person_id,
        dt idx,prod,date_diff(dt2,dt,DAY) gap,IF(a AND b2,1,0) cpt,IF(v AND v2,1,0) cvx,
        CASE sex_at_birth_concept_id WHEN 45878463 THEN 1 WHEN 45880669 THEN 0 END female,
        date_diff(dt,DATE(birth_datetime),DAY)/365.25 age FROM seq JOIN {src('person')} USING(person_id)
      WHERE rn=1 AND kinds=1 AND kinds2=1 AND prod=prod2 AND NOT b AND NOT a2
      AND date_diff(dt2,dt,DAY)=IF(prod=207,28,21)
      AND date_diff(dt,DATE(birth_datetime),DAY)/365.25 BETWEEN 18 AND 88),
    grid AS (
      SELECT *,date_add(idx,INTERVAL (ep*gap+rel) DAY) dt FROM chosen
        CROSS JOIN UNNEST([0,1]) ep CROSS JOIN UNNEST([-6,-3,1,4,8,11]) rel),
    acts AS (
      SELECT person_id,date dt,count(*) ak,avg(steps) st,avg(lightly_active_minutes) light,
        avg(fairly_active_minutes+very_active_minutes) mv FROM {src('activity_summary')} GROUP BY 1,2),
    zones AS (
      SELECT person_id,date dt,zone_name,avg(IF(minute_in_zone BETWEEN 0 AND 1440,minute_in_zone,NULL)) mins,
        count(*) k FROM {src('heart_rate_summary')}
      WHERE zone_name IN ('Out of Range','Fat Burn','Cardio','Peak') GROUP BY 1,2,3),
    pulse AS (
      SELECT person_id,dt,max(k) hk,IF(count(mins)=4,sum(mins),NULL) span FROM zones GROUP BY 1,2),
    nights AS (
      SELECT person_id,sleep_date dt,count(*) sk,avg(minute_asleep) sl,avg(minute_in_bed) bed
      FROM {src('sleep_daily_summary')} WHERE lower(cast(is_main_sleep as string)) in ('true','1')
      GROUP BY 1,2)
    SELECT pid,prod,gap,cpt,cvx,female,age,extract(year from idx) yr,extract(month from idx) mo,
      to_json_string(array_agg(struct(ep,rel,ak,st,light,mv,hk,span,sk,sl,bed) order by ep,rel)) days_json
    FROM grid LEFT JOIN acts USING(person_id,dt) LEFT JOIN pulse USING(person_id,dt)
    LEFT JOIN nights USING(person_id,dt)
    GROUP BY 1,2,3,4,5,6,7,8,9"""
def consume(rows):
    import pandas as pd
    p=pd.DataFrame.from_records([dict(r.items()) for r in rows],columns=list(FIELDS))
    keys=[(i,j) for i in range(2) for j in (-6,-3,1,4,8,11)]
    if len(p)!=rows.total_rows:raise ValueError('size')
    if len(p) and (p.pid.dtype.kind!='i' or p.pid.duplicated().any()
        or not p[['cpt','cvx']].isin([0,1]).all().all()
        or not p['prod'].map({207:28,208:21}).eq(p.gap).all()
        or not p.age.between(18,88).all() or not p.mo.between(1,12).all()
        or any([(r['ep'],r['rel']) for r in json.loads(j)]!=keys for j in p.days_json)):raise ValueError('pair')
    folder=OUT/'events24'
    folder.mkdir(exist_ok=False)
    meta=dict(code=digest(Path(__file__)),source=digest(OUT/'events24.sql'))
    for name,mask in [('dev',p.pid.mod(10)<7),('reserved',p.pid.mod(10)>=7)]:
        f=folder/(name+'.csv')
        p.loc[mask].sort_values('pid').to_csv(f,index=False)
        meta[name]=digest(f)
    write(folder/'qc.json',meta)
    print('D24_ACQUIRED')
if __name__=='__main__':execute('events24',sql,consume,ALLOW,FIELDS,sys.argv[1:]==['--paid'])
