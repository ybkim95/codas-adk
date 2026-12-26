"""D21 extended sleep schema and budget."""
import json,os,re,sys,hashlib,fcntl
from pathlib import Path
if __package__:
    from .d02_cost import OUT,ROOT,budget,digest,LIMIT,TIB,DiscoveryOnlyPolicy,DiscoveryInputManifest,write,SPLIT
    from .discovery_schema import require_scalar_fields
else:
    from d02_cost import OUT,ROOT,budget,digest,LIMIT,TIB,DiscoveryOnlyPolicy,DiscoveryInputManifest,write,SPLIT
    from discovery_schema import require_scalar_fields
PROC='procedure_date,procedure_concept_id,procedure_source_concept_id'
ALLOW={'procedure_occurrence':PROC,'activity_summary':'date,steps',
       'sleep_daily_summary':'sleep_date,minute_asleep,minute_in_bed,is_main_sleep',
       'sleep_daily_summary_ext':'sleep_date,total_minute_asleep,total_time_in_bed,is_main_sleep,sleep_start_time,sleep_end_time',
       'heart_rate_summary':'date,zone_name,minute_in_zone','person':'birth_datetime,sex_at_birth_concept_id'}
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
def labels(d):
    return f"""SELECT concept_id,concept_code,vocabulary_id FROM `{d}.concept`
      WHERE domain_id='Procedure' AND (
        (vocabulary_id='CPT4' AND concept_code IN ('45378','45380','45385','43235','43239','27130','27447','66984'))
        OR (vocabulary_id='HCPCS' AND concept_code IN ('G0105','G0121')))"""
def events(d):
    return f"""SELECT DISTINCT p.person_id,procedure_date idx,c.concept_code code,c.vocabulary_id vocab
      FROM {source(d,'procedure_occurrence')} p
      CROSS JOIN UNNEST([procedure_concept_id,procedure_source_concept_id]) cid
      JOIN labels c ON c.concept_id=cid WHERE procedure_date IS NOT NULL"""
def sql(d):
    return f"""WITH labels AS ({labels(d)}), events AS ({events(d)}),
    dev AS (SELECT * FROM events
        WHERE MOD(MOD(FARM_FINGERPRINT(CONCAT('D04:',CAST(person_id AS STRING))),10)+10,10)<7),
    available AS (
        SELECT code,vocab,person_id,idx FROM dev JOIN {source(d,'activity_summary')} USING(person_id)
        WHERE date_diff(idx,date,DAY) BETWEEN 8 AND 60
        GROUP BY 1,2,3,4 HAVING count(distinct date)>=21)
    SELECT code,vocab,25*DIV(count(distinct person_id),25) n_floor
    FROM available GROUP BY 1,2 HAVING count(distinct person_id)>=50 ORDER BY 1"""
FIELDS={'code':{'STRING'},'vocab':{'STRING'},'n_floor':{'INTEGER','INT64'}}
def consume(rows):
    out=[dict(r.items()) for r in rows]
    if len(out)>10 or any(r['n_floor']<50 or r['n_floor']%25 for r in out):raise ValueError('screen')
    write(OUT/'map21.json',out)
    for d in out:
        print(d['vocab'],d['code'],d['n_floor'])
    print('MAP21_END',digest(OUT/'map21.json'))
PREV={'screen','panel','events08','rx11','stay13','adm15','hb16','map17','function17','survey17','map18','mood18'}
def execute(stage,builder,consume,cols,fields,paid=False):
    if stage not in ['map21','endo21']:raise ValueError('stage')
    previous=PREV|({'map21'} if stage=='endo21' else set())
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
            if cap>int((.25 if stage=="map21" else .5)*TIB/6.25):raise ValueError('study cap')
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
if __name__=='__main__':execute('map21',sql,consume,{k:ALLOW[k] for k in ['procedure_occurrence','activity_summary']},FIELDS,sys.argv[1:]==['--paid'])
