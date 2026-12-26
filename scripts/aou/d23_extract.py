"""D23 repeated differentials and activity schema and budget."""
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
       'measurement':'measurement_date,measurement_datetime,measurement_concept_id,value_as_number,unit_concept_id',
       'person':'birth_datetime','visit_occurrence':'visit_start_date,visit_end_date,visit_concept_id',
       'drug_exposure':'drug_exposure_start_date,drug_concept_id'}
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
PREV={'screen','panel','events08','rx11','stay13','adm15','hb16','map17','function17','survey17','map18','mood18','map21','endo21','zones22'}
def execute(stage,builder,consume,cols,fields,paid=False):
    if stage!='cbc23':raise ValueError('stage')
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
            if cap>int(.55*TIB/6.25):raise ValueError('study cap')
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
FIELDS={k:I for k in 'pid t yr mo slot exact acute prior steroid drugmap'.split()}
FIELDS.update({k:{'FLOAT','FLOAT64'} for k in ['anc','alc','mcv']})
FIELDS.update(days_json={'STRING'},units={'STRING'})
def sql(d):
    def src(k):return source(d,k)
    return f"""WITH codes AS (
      SELECT concept_id,concept_code FROM `{d}.concept`
      WHERE vocabulary_id='LOINC' AND domain_id='Measurement' AND standard_concept='S'
      AND concept_code IN ('751-8','731-0','787-2')),
    drugs AS (
      SELECT DISTINCT descendant_concept_id did FROM `{d}.concept` c JOIN `{d}.concept_ancestor` a
      ON a.ancestor_concept_id=c.concept_id WHERE c.vocabulary_id='ATC' AND c.concept_code='H02AB'
      AND c.invalid_reason IS NULL),
    labs AS (
      SELECT person_id,measurement_date idx,c.concept_code code,
          IF(u.vocabulary_id='UCUM',u.concept_code,NULL) unit,
          cast(value_as_number AS FLOAT64) val,measurement_datetime tm
      FROM {src('measurement')} m JOIN codes c ON c.concept_id=m.measurement_concept_id
      LEFT JOIN `{d}.concept` u ON u.concept_id=m.unit_concept_id
      WHERE measurement_date IS NOT NULL),
    daily AS (
      SELECT person_id,idx,
        max(IF(code='751-8',unit,NULL)) nu,max(IF(code='731-0',unit,NULL)) lu,
        IF(countif(code='751-8')=1,max(IF(code='751-8',val,NULL)),NULL) n,
        IF(countif(code='731-0')=1,max(IF(code='731-0',val,NULL)),NULL) l,
        IF(countif(code='787-2')=1,max(IF(code='787-2' AND unit='fL',val,NULL)),NULL) mcv,
        max(IF(code='751-8',tm,NULL)) nt,max(IF(code='731-0',tm,NULL)) lt
      FROM labs GROUP BY 1,2 HAVING countif(code='751-8')>=1 AND countif(code='731-0')>=1),
    seq AS (
      SELECT *,date_diff(idx,lag(idx) over(partition by person_id order by idx),DAY) gap,
        date_diff(idx,min(idx) over(partition by person_id),DAY) t FROM daily),
    acts AS (
      SELECT person_id,date dt,avg(steps) st,avg(lightly_active_minutes) light,
        avg(fairly_active_minutes+very_active_minutes) mv FROM {src('activity_summary')}
      GROUP BY 1,2 HAVING count(*)=1),
    ages AS (
      SELECT person_id,idx,t,n,l,mcv,nu,lu,nt,lt FROM seq JOIN {src('person')} USING(person_id)
      WHERE (gap IS NULL OR gap>=36) AND date_diff(idx,DATE(birth_datetime),DAY)/365.25 BETWEEN 18 AND 88),
    zones AS (
      SELECT person_id,date dt,zone_name,avg(IF(minute_in_zone BETWEEN 0 AND 1440,minute_in_zone,NULL)) mins,
        count(*) k FROM {src('heart_rate_summary')}
      WHERE zone_name IN ('Out of Range','Fat Burn','Cardio','Peak') GROUP BY 1,2,3),
    pulse AS (
      SELECT person_id,dt,sum(mins) span FROM zones GROUP BY 1,2 HAVING count(mins)=4 AND max(k)=1),
    history AS (
      SELECT person_id,idx,to_json_string(array_agg(struct(date_diff(idx,dt,DAY) AS lagday,st,light,mv,span)
        ORDER BY dt)) days_json
      FROM ages JOIN acts USING(person_id) LEFT JOIN pulse USING(person_id,dt)
      WHERE date_diff(idx,dt,DAY) BETWEEN 1 AND 35 GROUP BY 1,2),
    anchors AS (SELECT * FROM ages JOIN history USING(person_id,idx)),
    visits AS (
      SELECT person_id,idx,
        max(IF(coalesce(visit_end_date,visit_start_date)>=date_sub(idx,INTERVAL 7 DAY),1,0)) acute,
        max(IF(visit_start_date<date_sub(idx,INTERVAL 7 DAY),1,0)) prior
      FROM anchors JOIN {src('visit_occurrence')} USING(person_id)
      WHERE visit_concept_id IN (262,9201,9203)
        AND visit_start_date<=idx AND coalesce(visit_end_date,visit_start_date)>=date_sub(idx,INTERVAL 35 DAY)
      GROUP BY 1,2),
    meds AS (
      SELECT DISTINCT person_id,idx,1 steroid FROM anchors JOIN {src('drug_exposure')} USING(person_id)
        JOIN drugs ON drug_concept_id=did WHERE date_diff(idx,drug_exposure_start_date,DAY) BETWEEN 0 AND 30)
    SELECT FARM_FINGERPRINT(CONCAT('D04:',CAST(person_id AS STRING))) pid,t,
      extract(year from idx) yr,extract(month from idx) mo,
      CASE WHEN nt IS NULL OR extract(hour from nt)=0 THEN 0
           WHEN extract(hour from nt)<12 THEN 1 WHEN extract(hour from nt)<17 THEN 2 ELSE 3 END slot,
      CASE WHEN nt=lt AND nt IS NOT NULL THEN 1 WHEN nt IS NULL AND lt IS NULL THEN 0 ELSE -1 END exact,
      IF(nu=lu AND nu IN ('10*3/uL','10*9/L'),nu,'other') units,n anc,l alc,mcv,
      coalesce(acute,0) acute,coalesce(prior,0) prior,coalesce(steroid,0) steroid,
      IF((SELECT count(*) FROM drugs)>0,1,0) drugmap,days_json
    FROM anchors LEFT JOIN visits USING(person_id,idx) LEFT JOIN meds USING(person_id,idx)"""
def consume(rows):
    import pandas as pd
    p=pd.DataFrame.from_records([dict(r.items()) for r in rows])
    if (len(p)!=rows.total_rows or p.empty or p.pid.dtype.kind!='i' or p.pid.isna().any()
        or p.duplicated(['pid','t']).any() or not p.drugmap.eq(1).all()
        or not p.exact.isin([-1,0,1]).all() or not p.slot.isin(range(4)).all()
        or not p[['acute','prior','steroid']].isin([0,1]).all().all()
        or not p.mo.between(1,12).all() or not p.units.isin(['10*3/uL','10*9/L','other']).all()):
        raise ValueError('anchor')
    p=p.sort_values(['pid','t'])
    if p.groupby('pid').t.diff().lt(36).any():raise ValueError('overlap')
    p['valid']=((p.units!='other')&p.exact.ge(0)&p.anc.between(.05,80)&p.alc.between(.05,40)).astype(int)
    p['control']=p.mcv.between(50,140).astype(int)
    folder=OUT/'cbc23'
    folder.mkdir(exist_ok=False)
    meta=dict(code=digest(Path(__file__)),source=digest(OUT/'cbc23.sql'))
    for key,mask in [('dev',p.pid.mod(10)<7),('reserved',p.pid.mod(10)>=7)]:
        for suffix,cols in [('x','pid t yr mo slot exact units acute prior steroid valid control days_json'),
                            ('y','pid t anc alc mcv')]:
            f=folder/(key+suffix+'.csv')
            p.loc[mask,cols.split()].to_csv(f,index=False)
            meta[key+suffix]=digest(f)
    write(folder/'qc.json',meta)
    print('D23_ACQUIRED')
if __name__=='__main__':execute('cbc23',sql,consume,ALLOW,FIELDS,sys.argv[1:]==['--paid'])
