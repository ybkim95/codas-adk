"""D17 single-day paired survey mapping. No later substitute or free text."""
if __package__:from . import d17_function as q
else:import d17_function as q
import json,sys
from pathlib import Path
I={'INTEGER','INT64'}
FIELDS={k:I for k in 'pid fatigue limitation female yr mo eligible_a answered_a'.split()}
FIELDS.update(age={'FLOAT','FLOAT64'},days_json={'STRING'})
def mapping():
    for name,h,code,first,seq in [
       ('map17','c96e5238e2ec2815dc890e86317b8c99b7897a9095da8dd38b30a224806b9caf',1585748,1585749,
        ['None','Mild','Moderate','Severe','Very Severe']),
       ('function17','f8bdb76a87fb16f4d9fcfd7e631766e3582dc308f0f55d475cf2fbfc71f93828',1585741,1585742,
        ['Completely','Mostly','Moderately','A Little','Not At All'])]:
        f=q.OUT/(name+'.json')
        if q.digest(f)!=h:raise ValueError('vocabulary')
        opts={r['aid']:r['alabel'].split(': ')[-1] for r in json.loads(f.read_text()) if r['qid']==code}
        if [opts.get(first+i) for i in range(5)]!=seq:raise ValueError('answer order')
def sql(d):
    def src(k):return q.source(d,k)
    return f"""WITH daily AS (
        SELECT person_id,DATE(survey_datetime) idx,
          IF(countif(question_concept_id=1585748)=1,
            max(IF(question_concept_id=1585748 AND answer_concept_id BETWEEN 1585749 AND 1585753,answer_concept_id-1585749,NULL)),NULL) fatigue,
          IF(countif(question_concept_id=1585741)=1,
            max(IF(question_concept_id=1585741 AND answer_concept_id BETWEEN 1585742 AND 1585746,answer_concept_id-1585742,NULL)),NULL) limitation
        FROM {src('ds_survey')} WHERE question_concept_id IN (1585748,1585741) AND survey_datetime IS NOT NULL
        GROUP BY 1,2 QUALIFY row_number() OVER(PARTITION BY person_id ORDER BY idx)=1),
    anchors AS (
        SELECT person_id,FARM_FINGERPRINT(CONCAT('D04:',CAST(person_id AS STRING))) pid,idx,
          date_diff(idx,DATE(birth_datetime),DAY)/365.25 age,
          CASE sex_at_birth_concept_id WHEN 45878463 THEN 1 WHEN 45880669 THEN 0 END female,
          fatigue,limitation
        FROM daily JOIN {src('person')} USING(person_id)
        WHERE date_diff(idx,DATE(birth_datetime),DAY)/365.25 BETWEEN 18 AND 88),
    counts AS (
        SELECT count(*) eligible_a,countif(fatigue IS NOT NULL AND limitation IS NOT NULL) answered_a
        FROM anchors WHERE mod(mod(pid,10)+10,10)<7),
    act AS (
        SELECT person_id,date dt,avg(steps) st,avg(lightly_active_minutes) lt,
          avg(fairly_active_minutes+very_active_minutes) mv
        FROM {src('activity_summary')} GROUP BY 1,2 HAVING count(*)=1),
    zones AS (
        SELECT person_id,date dt,zone_name,avg(IF(minute_in_zone BETWEEN 0 AND 1440,minute_in_zone,NULL)) mins,
          count(*) k FROM {src('heart_rate_summary')}
        WHERE zone_name IN ('Out of Range','Fat Burn','Cardio','Peak') GROUP BY 1,2,3),
    pulse AS (
        SELECT person_id,dt,sum(mins) wear FROM zones
        GROUP BY 1,2 HAVING count(mins)=4 AND max(k)=1),
    sleep_rows AS (
        SELECT person_id,sleep_date dt,avg(minute_asleep) sl,avg(minute_in_bed) bed
        FROM {src('sleep_daily_summary')}
        WHERE lower(cast(is_main_sleep as string)) in ('true','1') GROUP BY 1,2 HAVING count(*)=1),
    windows AS (
        SELECT a.pid,a.fatigue,a.limitation,a.age,a.female,extract(year from a.idx) yr,extract(month from a.idx) mo,
        to_json_string(array_agg(struct(date_diff(a.idx,b.dt,DAY) AS lagday,b.st,b.lt,b.mv,h.wear,s.sl,s.bed))) days_json
        FROM anchors a JOIN act b USING(person_id) LEFT JOIN pulse h USING(person_id,dt)
        LEFT JOIN sleep_rows s USING(person_id,dt) WHERE date_diff(a.idx,b.dt,DAY) BETWEEN 1 AND 28
        AND a.fatigue IS NOT NULL AND a.limitation IS NOT NULL
        GROUP BY 1,2,3,4,5,6,7)
    SELECT w.pid,w.fatigue,w.limitation,w.age,w.female,w.yr,w.mo,w.days_json,c.eligible_a,c.answered_a
    FROM windows w CROSS JOIN counts c"""
def consume(rows):
    import pandas as pd
    p=pd.DataFrame.from_records([dict(r.items()) for r in rows])
    if (len(p)!=rows.total_rows or p.empty or not p.pid.is_unique or p.pid.isna().any() or p.pid.dtype.kind!='i'
        or not p[['fatigue','limitation']].isin(range(5)).all().all() or not p.age.between(18,88).all()
        or not p.mo.between(1,12).all() or not p.yr.between(2016,2025).all()
        or p.eligible_a.nunique()!=1 or p.answered_a.nunique()!=1):raise ValueError('paired timeline')
    folder=q.OUT/'survey17'
    folder.mkdir(exist_ok=False)
    meta=dict(total=int(p.eligible_a.iloc[0]),both=int(p.answered_a.iloc[0]))
    for name,mask in [('dev',p.pid.mod(10)<7),('reserved',p.pid.mod(10)>=7)]:
        # Keep labels separate from the pre-outcome QC file.
        for key,sub in [('x',p.drop(columns=['fatigue','limitation','eligible_a','answered_a'])),
                        ('y',p[['pid','fatigue','limitation']])]:
            f=folder/(name+key+'.csv')
            sub.loc[mask].to_csv(f,index=False)
            meta[name+key]=q.digest(f)
    meta.update(source=q.digest(q.OUT/'survey17.sql'),code=q.digest(Path(__file__)))
    q.write(folder/'qc.json',meta)
    print('D17_ACQUIRED')
if __name__=='__main__':
    mapping()
    q.execute('survey17',sql,consume,q.ALLOW,FIELDS,sys.argv[1:]==['--paid'])
