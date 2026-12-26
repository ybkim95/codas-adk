"""D02. Metadata plus dry-run only. No participant result or billed execution."""
import os,re
from scripts.aou.v104_live import source,SPLIT
CODES='4548-4 2085-9 2571-8 13457-7 2093-3 8462-4 8480-6 2345-7 1742-6 2160-0 1751-7 718-7 6690-2 1988-5 30522-7 777-3 6768-6 1920-8 3094-0 3084-1 3016-3 39156-5'.split()
def sql(d):
    return f"""WITH a AS (
      SELECT person_id,date FROM {source(d,'activity_summary','date,steps')}
      WHERE steps BETWEEN 100 AND 45000 GROUP BY 1,2
    ), m AS (
      SELECT person_id,measurement_date dt,c.concept_code code,u.concept_code unit
      FROM {source(d,'measurement','measurement_date,measurement_concept_id,unit_concept_id,value_as_number')} m
      JOIN `{d}.concept` c ON measurement_concept_id=c.concept_id
      JOIN `{d}.concept` u ON unit_concept_id=u.concept_id
      WHERE c.vocabulary_id='LOINC' AND c.standard_concept='S' AND c.domain_id='Measurement'
      AND c.concept_code IN ({','.join(repr(c) for c in CODES)}) AND u.vocabulary_id='UCUM'
      AND m.value_as_number IS NOT NULL AND measurement_date IS NOT NULL
      GROUP BY 1,2,3,4
    ), seq AS (
      SELECT *,lag(dt) over(partition by person_id,code,unit order by dt) prev FROM m
    ), ix AS (
      SELECT * FROM seq WHERE date_diff(dt,prev,DAY)>14
      QUALIFY row_number() over(partition by person_id,code,unit order by dt)=1
    ), valid AS (
      SELECT person_id,code,unit,dt FROM ix JOIN a USING(person_id)
      WHERE date_diff(dt,date,DAY) BETWEEN 1 AND 112 GROUP BY 1,2,3,4
      HAVING countif(date_diff(dt,date,DAY)<=56)>=14 AND countif(date_diff(dt,date,DAY)>56)>=14
    ), support AS (
      SELECT distinct v.person_id,code,unit FROM valid v JOIN m USING(person_id,code,unit)
      WHERE date_diff(m.dt,v.dt,DAY) BETWEEN 150 AND 210
    )
    SELECT code,unit,COUNT(*) n FROM support GROUP BY 1,2 HAVING n>=100"""
def dry():
    from google.cloud import bigquery as b
    d=os.environ['WORKSPACE_CDR']
    if not re.fullmatch(r'[\w-]+\.C2025Q4R6',d): raise ValueError('CDR')
    client=b.Client(project=os.environ['GOOGLE_PROJECT'],location='us-central1')
    available={t.table_id for t in client.list_tables(d)}
    names='measurement person observation observation_period condition_occurrence drug_exposure visit_occurrence procedure_occurrence death physical_measurement activity_summary sleep_daily_summary sleep_level steps_intraday heart_rate_intraday heart_rate_summary ds_fitbit_device ds_survey survey_conduct participant_summary'.split()
    print('SCHEMA ONLY',len(available),[n for n in names if n in available])
    query=sql(d)
    if query.count('WHERE '+SPLIT)!=2: raise ValueError('missing A')
    args=[b.ScalarQueryParameter('split_salt','INT64',0),b.ScalarQueryParameter('holdout_permille','INT64',500)]
    est=client.query(query,job_config=b.QueryJobConfig(dry_run=True,use_query_cache=False,query_parameters=args)).total_bytes_processed
    print('D02 dry',len(CODES),round(est/2**30,3),'GiB list USD',round(est*6.25/2**40,4))
if __name__=='__main__': dry()
