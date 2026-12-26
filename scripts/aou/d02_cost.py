"""One shared cap for post-D01 discovery. No holdout output. Use separate versioned stages."""
from pathlib import Path
import fcntl,hashlib,json,os,re,sys
from scripts.aou.v104_live import SPLIT,TABLES,ROOT,TIB,DiscoveryInputManifest,DiscoveryOnlyPolicy,write
from scripts.aou.v104_measure import digest
OUT=ROOT.parent/'discovery_d02'
LIMIT=int(5.50*TIB/6.25)
def validate(query,d):
    refs=re.findall(r'`([^`]+)`',query)
    if not re.fullmatch(r'[\w-]+\.C2025Q4R6',d) or not refs or any(r not in [d+'.'+k for k in TABLES] for r in refs):
        raise ValueError('scope')
    if not query.strip().lower().startswith('with ') or ';' in query or ' UNION DISTINCT ' in query:
        raise ValueError('shape')
    for ref in refs:
        if ref.split('.')[-1] in ('concept','concept_ancestor'): continue
        if query.count('`'+ref+'` WHERE '+SPLIT+')')!=refs.count(ref): raise ValueError('share')
    return refs
def budget(est,entries,stage):
    reserved=sum(e['cap'] for e in entries.values())
    cap=min(int((.25 if stage=='screen' else 1.)*TIB/6.25),LIMIT-reserved,(int(est*1.10)//2**20+20)*2**20)
    if not 0<est<=cap or stage in entries: raise ValueError('cap or repeated job')
    return cap
def execute(stage,builder,consume,paid):
    from google.cloud import bigquery as b
    os.umask(0o077)
    if stage not in ('screen','panel','panel_repair'): raise ValueError('stage')
    d=os.environ['WORKSPACE_CDR']
    query=builder(d)
    refs=validate(query,d)
    old=json.loads((ROOT/'costs.json').read_text())
    if sum(r['billed'] for r in old.values())+LIMIT>int(40*TIB/6.25): raise ValueError('overall cap')
    OUT.mkdir(mode=0o700,exist_ok=True)
    client=b.Client(project=os.environ['GOOGLE_PROJECT'],location='us-central1')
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
def screen(rows):
    out=[]
    for r in rows:
        if r.n<100: raise ValueError('size')
        out.append([r.code,r.unit,int(r.n)//25*25])
    write(OUT/'support.json',out)
    for item in sorted(out):print(*item)
if __name__=='__main__':
    import d02_plan
    if digest(Path(d02_plan.__file__))!='49bbffef7c0d64bc5395700473aeb76305d0d0f3918bbae08a325729fef29d5c': raise ValueError('plan')
    execute('screen',d02_plan.sql,screen,sys.argv[1:]==['--paid'])
