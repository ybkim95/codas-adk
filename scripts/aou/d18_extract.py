"""D18 lock COPE dates before sensor or response filtering."""
if __package__:from . import d18_map as q
else:import d18_map as q
import json,sys
from pathlib import Path
WAVE='COVID-19 Participant Experience (COPE) Survey'
I={'INTEGER','INT64'}
FIELDS={k:I for k in 'pid score female yr mo gap eligible_a answered_a repeated_a'.split()}
FIELDS.update(age={'FLOAT','FLOAT64'},days_json={'STRING'})
CHOICE={1332821:'Not at all',1332917:'Several days',1332906:'More than half the days',1332933:'Nearly every day'}
def mapping():
    f=q.OUT/'map18.json'
    if q.digest(f)!='a08b95633f0a8b1831414d69e9e5717fe9ca9bbe0c5fec49d8cb137329ecbbd7':raise ValueError('vocabulary')
    for i,code in enumerate([1333281,1333274],1):
        opts={r['aid']:r['alabel'] for r in json.loads(f.read_text()) if r['qid']==code and r['wave']==WAVE and r['qlabel']=='phq_9_'+str(i)}
        if any(opts.get(k)!=v for k,v in CHOICE.items()):raise ValueError('answer order')
def sql(d):
    def src(k):return q.source(d,k)
    points=' '.join(f'WHEN {aid} THEN {i}' for i,aid in enumerate(CHOICE))
    return f"""WITH daily AS (
        SELECT person_id,DATE(survey_datetime) idx,
          IF(countif(question_concept_id=1333281)=1 AND countif(question_concept_id=1333274)=1,
          max(IF(question_concept_id=1333281,CASE answer_concept_id {points} END,NULL))+
          max(IF(question_concept_id=1333274,CASE answer_concept_id {points} END,NULL)),NULL) score
        FROM {src('ds_survey')} WHERE survey='{WAVE}' AND survey_datetime IS NOT NULL GROUP BY 1,2),
    gaps AS (
        SELECT *,date_diff(idx,min(idx) over(partition by person_id),DAY) gap FROM daily),
    chosen AS (
        SELECT * FROM gaps WHERE gap=0 OR gap BETWEEN 60 AND 300
        QUALIFY row_number() OVER(PARTITION BY person_id ORDER BY idx)<=2),
    anchors AS (
        SELECT person_id,FARM_FINGERPRINT(CONCAT('D04:',CAST(person_id AS STRING))) pid,idx,gap,
          date_diff(idx,DATE(birth_datetime),DAY)/365.25 age,
          CASE sex_at_birth_concept_id WHEN 45878463 THEN 1 WHEN 45880669 THEN 0 END female,score
        FROM chosen JOIN {src('person')} USING(person_id)
        WHERE date_diff(idx,DATE(birth_datetime),DAY)/365.25 BETWEEN 18 AND 88),
    counts AS (
        SELECT countif(gap=0) eligible_a,countif(gap=0 AND score IS NOT NULL) answered_a,
        countif(gap>0 AND score IS NOT NULL) repeated_a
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
        SELECT a.pid,a.score,a.gap,a.age,a.female,extract(year from a.idx) yr,extract(month from a.idx) mo,
        to_json_string(array_agg(struct(date_diff(a.idx,b.dt,DAY)-14 AS lagday,b.st,b.lt,b.mv,h.wear,s.sl,s.bed))) days_json
        FROM anchors a JOIN act b USING(person_id) LEFT JOIN pulse h USING(person_id,dt)
        LEFT JOIN sleep_rows s USING(person_id,dt) WHERE date_diff(a.idx,b.dt,DAY) BETWEEN 15 AND 42
        AND a.score IS NOT NULL GROUP BY 1,2,3,4,5,6,7)
    SELECT w.pid,w.score,w.gap,w.age,w.female,w.yr,w.mo,w.days_json,c.eligible_a,c.answered_a,c.repeated_a
    FROM windows w CROSS JOIN counts c"""
def consume(rows):
    import pandas as pd
    p=pd.DataFrame.from_records([dict(r.items()) for r in rows])
    if (len(p)!=rows.total_rows or p.empty or p.pid.isna().any() or p.pid.dtype.kind!='i'
        or p.assign(later=p.gap.gt(0)).duplicated(['pid','later']).any()
        or not p.score.isin(range(7)).all() or not p.age.between(18,88).all()
        or not (p.gap.eq(0)|p.gap.between(60,300)).all() or not p.mo.between(1,12).all()
        or not p.yr.between(2019,2022).all() or any(p[k].nunique()!=1 for k in ['eligible_a','answered_a','repeated_a'])):
        raise ValueError('timeline')
    folder=q.OUT/'mood18'
    folder.mkdir(exist_ok=False)
    meta=dict(total=int(p.eligible_a.iloc[0]),both=int(p.answered_a.iloc[0]),later=int(p.repeated_a.iloc[0]))
    for name,mask in [('dev',p.pid.mod(10)<7),('reserved',p.pid.mod(10)>=7)]:
        for visit,sel in [('a',p.gap.eq(0)),('b',p.gap.gt(0))]:
            for key,cols in [('x','pid gap age female yr mo days_json'),('y','pid gap score')]:
                f=folder/(name+visit+key+'.csv')
                p.loc[mask&sel,cols.split()].sort_values('pid').to_csv(f,index=False)
                meta[name+visit+key]=q.digest(f)
    meta.update(source=q.digest(q.OUT/'mood18.sql'),code=q.digest(Path(__file__)))
    q.write(folder/'qc.json',meta)
    print('D18_ACQUIRED')
if __name__=='__main__':
    mapping()
    q.execute('mood18',sql,consume,q.ALLOW,FIELDS,sys.argv[1:]==['--paid'])
