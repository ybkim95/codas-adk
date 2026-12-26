"""Versioned discovery-only allowlist and budget for two survey items. Never request answer text."""
import json,os,re,sys,hashlib,fcntl
from pathlib import Path
if __package__:
    from .d02_cost import OUT,ROOT,budget,digest,LIMIT,TIB,DiscoveryOnlyPolicy,DiscoveryInputManifest,write,SPLIT
    from .discovery_schema import require_scalar_fields
else:
    from d02_cost import OUT,ROOT,budget,digest,LIMIT,TIB,DiscoveryOnlyPolicy,DiscoveryInputManifest,write,SPLIT
    from discovery_schema import require_scalar_fields
SURVEY='question_concept_id,answer_concept_id,survey_datetime'
ALLOW={'ds_survey':SURVEY,'activity_summary':'date,steps,lightly_active_minutes,fairly_active_minutes,very_active_minutes',
       'sleep_daily_summary':'sleep_date,minute_asleep,minute_in_bed,is_main_sleep',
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
def sql(d):
    return f"""WITH labels AS (
      SELECT concept_id,concept_name,concept_code FROM `{d}.concept`
      WHERE vocabulary_id='PPI' AND regexp_contains(lower(concat(concept_name,' ',concept_code)),r'overallhealth|everyday|carry out')),
    opts AS (
      SELECT s.question_concept_id qid,s.answer_concept_id aid
      FROM {source(d,'ds_survey')} s JOIN labels q ON s.question_concept_id=q.concept_id
      WHERE s.survey_datetime IS NOT NULL AND MOD(MOD(FARM_FINGERPRINT(CONCAT('D04:',CAST(s.person_id AS STRING))),10)+10,10)<7
      GROUP BY 1,2 HAVING count(distinct s.person_id)>=100)
    SELECT opts.qid,opts.aid,q.concept_code qlabel,a.concept_name alabel
    FROM opts JOIN labels q ON opts.qid=q.concept_id
    JOIN `{d}.concept` a ON opts.aid=a.concept_id WHERE a.vocabulary_id='PPI'
    AND regexp_contains(lower(concat(q.concept_code,' ',a.concept_name)),r'completely|mostly|moderately|everyday|carryout|carry out|physactiv|physicalact|dailyactiv')
    ORDER BY 1,2"""
FIELDS={'qid':{'INTEGER','INT64'},'aid':{'INTEGER','INT64'},'qlabel':{'STRING'},'alabel':{'STRING'}}
def consume(rows):
    out=[dict(r.items()) for r in rows]
    if len(out)>250:raise ValueError('vocabulary size')
    write(OUT/'function17.json',out)
    for d in out:
        print(*d.values())
    print('FUNC17_END',digest(OUT/'function17.json'))
PREV={'screen','panel','events08','rx11','stay13','adm15','hb16','map17'}
def execute(stage,builder,consume,cols,fields,paid=False):
    if stage not in ['function17','survey17']:raise ValueError('stage')
    previous=PREV|({'function17'} if stage=='survey17' else set())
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
            if cap>int((.15 if stage=="function17" else .5)*TIB/6.25):raise ValueError('study cap')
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
if __name__=='__main__':execute('function17',sql,consume,{'ds_survey':SURVEY},FIELDS,sys.argv[1:]==['--paid'])
