"""V10.4 Workbench only. One specific authorized discovery run, never launch on import."""
from pathlib import Path
import fcntl, hashlib, json, math, os, re, sys
from codas.aou.cohort import _SPLIT_SQL
from codas.core.discovery_firewall import DiscoveryInputManifest, DiscoveryOnlyPolicy

ROOT = Path.home() / "codas_v104_31c5d5ef" / "discovery_104a"
TIB = 2**40
LIMIT = 40*TIB*4//25  # $6.25/TiB, no free allowance assumed
TABLES = "measurement concept concept_ancestor activity_summary heart_rate_summary sleep_daily_summary person drug_exposure visit_occurrence ds_fitbit_device heart_rate_intraday steps_intraday".split()
SPLIT = _SPLIT_SQL+" >= @holdout_permille"
def source(d, table, columns):
    if table not in TABLES or table in ("concept","concept_ancestor"):
        raise ValueError(table)
    return f"(SELECT person_id,{columns} FROM `{d}.{table}` WHERE {SPLIT})"

def qa(d):
    return f"""WITH m AS (
      SELECT measurement_concept_id cid, unit_concept_id u, count(distinct person_id) n,
      countif(value_as_number between 3 and 20) inrange, count(*) tot
      FROM {source(d,"measurement","measurement_concept_id,unit_concept_id,value_as_number")}
      WHERE measurement_concept_id IN (3004410,3038553)
      GROUP BY 1,2 HAVING count(distinct person_id)>=100
    ), drugs AS (
      SELECT concept_code, count(distinct concept_id) k, count(distinct descendant_concept_id) descendants
      FROM `{d}.concept` c JOIN `{d}.concept_ancestor` a ON a.ancestor_concept_id=c.concept_id
      WHERE vocabulary_id='ATC' AND concept_code IN ('A10','C02','C03','C07','C08','C09','C10AA')
        AND invalid_reason IS NULL GROUP BY 1
    )
    SELECT CONCAT(CAST(cid AS STRING),' ',c.concept_name,' ',c.concept_code) item,
        u id, uc.concept_code unit, n size_n, IF(cid=3004410,round(100*safe_divide(inrange,tot),1),NULL) pct
    FROM m JOIN `{d}.concept` c ON c.concept_id=cid LEFT JOIN `{d}.concept` uc ON uc.concept_id=u
    UNION ALL SELECT 'ATC',k,concept_code,descendants,NULL FROM drugs
    UNION ALL SELECT 'zone',NULL,zone_name,count(distinct person_id),NULL
    FROM {source(d,"heart_rate_summary","zone_name")} GROUP BY zone_name HAVING count(distinct person_id)>=100"""

def cap_for(estimate, available):
    if type(estimate) is not int or estimate<=0:
        raise ValueError("no estimate")
    cap = (math.ceil(estimate/2**20)+256)*2**20
    if cap>available:
        raise PermissionError("aggregate byte ceiling")
    return cap

def write(p,obj):
    tmp=p.with_suffix('.partial')
    tmp.write_text(json.dumps(obj,indent=2,default=str))
    tmp.replace(p)

def execute(stage, builder, consume, *, paid=False):
    from google.cloud import bigquery as b
    d=os.environ["WORKSPACE_CDR"]
    if not re.fullmatch(r"[\w-]+\.C2025Q4R6",d) or not (ROOT.parent/"synthetic_v104.json").is_file():
        raise PermissionError("wrong environment")
    os.umask(0o077)
    ROOT.mkdir(exist_ok=True,mode=0o700)
    c=b.Client(project=os.environ["GOOGLE_PROJECT"],location="us-central1")
    sql=builder(d)
    refs=re.findall(r"`([^`]+)`",sql)
    if not refs or any(x not in [d+'.'+t for t in TABLES] for x in refs):
        raise PermissionError("table outside protocol")
    if sql.count("WHERE "+SPLIT)!=sum(x.split('.')[-1] not in ('concept','concept_ancestor') for x in refs):
        raise PermissionError("missing source isolation")
    key=hashlib.sha256(sql.encode()).hexdigest()
    args=[b.ScalarQueryParameter("split_salt","INT64",0),b.ScalarQueryParameter("holdout_permille","INT64",500)]
    receipt=ROOT/'costs.json'
    with (ROOT/'run.lock').open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        entries=json.loads(receipt.read_text()) if receipt.exists() else {}
        spent=sum(v["cap"] for v in entries.values())
        policy=DiscoveryOnlyPolicy(DiscoveryInputManifest(run_id=stage,output_root=str(ROOT),
            audit_log_path=str(ROOT/"access_audit.jsonl"),approved_bigquery_tables=tuple(refs),
            allow_paid_bigquery=paid,max_bq_bytes_per_job=LIMIT,max_bq_bytes_per_run=LIMIT))
        policy.check_bigquery_sql(sql,dry_run=True)
        (ROOT/(stage+'_'+key[:10]+'.sql')).write_text(sql)
        if stage not in entries:
            est=c.query(sql,job_config=b.QueryJobConfig(dry_run=True,use_query_cache=False,query_parameters=args)).total_bytes_processed
            print(stage,'estimate GiB',round(est/2**30,3),'USD',round(est*6.25/TIB,4),flush=True)
            cap=cap_for(est,LIMIT-spent)
            if not paid:
                return
            policy.check_bigquery_sql(sql,dry_run=False,estimated_bytes=est)
            jobid='codas104a_'+stage+'_'+key[:16]
            entries[stage]=dict(cap=cap,estimate=est,job=jobid,sql=key,
                script_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
            write(receipt,entries)
            job=c.query(sql,job_id=jobid,job_config=b.QueryJobConfig(
                maximum_bytes_billed=cap,query_parameters=args,use_query_cache=True),job_retry=None)
        else:
            if entries[stage]['sql']!=key or not paid:
                raise PermissionError("already reserved")
            job=c.get_job(entries[stage]["job"])
        rows=job.result(page_size=5000)
        entries[stage].update(billed=job.total_bytes_billed,cache=job.cache_hit)
        write(receipt,entries)
        print(stage,"billed USD equivalent",round((job.total_bytes_billed or 0)*6.25/TIB,4),
              "total reserved USD",round(sum(v['cap'] for v in entries.values())*6.25/TIB,4),flush=True)
        consume(rows)

def check_units(rows):
    data=[dict(r.items()) for r in rows]
    write(ROOT/'units.json',data)
    for r in data:
        print(*r.values())
if __name__=="__main__":
    if sys.argv[1:] in (['qa'],['qa','--paid']):
        execute('qa',qa,check_units,paid='--paid' in sys.argv)
    else:
        raise SystemExit("qa [--paid]")
