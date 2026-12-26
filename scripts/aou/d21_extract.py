"""Earliest endoscopy with prior activity, no selection on sleep or subsequent output."""
import json,sys
from pathlib import Path
if __package__: from . import d21_scope as q
else: import d21_scope as q
I={'INTEGER','INT64'}
FIELDS={k:I for k in 'pid colon both near female yr mo'.split()}
FIELDS.update(age={'FLOAT','FLOAT64'},days_json={'STRING'})
def sql(d):
    def src(k):return q.source(d,k)
    return f"""WITH labels AS ({q.labels(d)}), events AS ({q.events(d)}),
    daily AS (
      SELECT person_id,idx,max(IF(code IN ('43235','43239'),1,0)) egd,
        max(IF(code IN ('45378','45380','45385','G0105','G0121'),1,0)) colon
      FROM events WHERE code NOT IN ('27130','27447','66984') GROUP BY 1,2),
    adj AS (
      SELECT *,IF(date_diff(idx,lag(idx) over w,DAY)<=35 OR date_diff(lead(idx) over w,idx,DAY)<=14,1,0) near
      FROM daily WINDOW w AS (PARTITION BY person_id ORDER BY idx)),
    act AS (
      SELECT person_id,date dt,IF(count(*)=1,avg(steps),NULL) st FROM {src('activity_summary')} GROUP BY 1,2),
    prior AS (
      SELECT person_id,idx,colon,colon*egd both,near FROM adj JOIN act USING(person_id)
      WHERE date_diff(idx,dt,DAY) BETWEEN 8 AND 60 GROUP BY 1,2,3,4,5 HAVING count(*)>=21),
    first_visit AS (
      SELECT * FROM prior QUALIFY row_number() over(partition by person_id order by idx)=1),
    chosen AS (
      SELECT *,FARM_FINGERPRINT(CONCAT('D04:',CAST(person_id AS STRING))) pid,
        date_diff(idx,DATE(birth_datetime),DAY)/365.25 age,
        CASE sex_at_birth_concept_id WHEN 45878463 THEN 1 WHEN 45880669 THEN 0 END female
      FROM first_visit JOIN {src('person')} USING(person_id)
      WHERE date_diff(idx,DATE(birth_datetime),DAY)/365.25 BETWEEN 18 AND 88),
    grid AS (
      SELECT *,date_add(idx,interval rel DAY) dt FROM chosen CROSS JOIN UNNEST(generate_array(-35,7)) rel),
    zones AS (
      SELECT person_id,date dt,zone_name,avg(IF(minute_in_zone BETWEEN 0 AND 1440,minute_in_zone,NULL)) mins,
        count(*) k FROM {src('heart_rate_summary')}
      WHERE zone_name IN ('Out of Range','Fat Burn','Cardio','Peak') GROUP BY 1,2,3),
    pulse AS (
      SELECT person_id,dt,sum(mins) coverage FROM zones GROUP BY 1,2 HAVING count(mins)=4 AND max(k)=1),
    sleep1 AS (
      SELECT person_id,sleep_date dt,avg(minute_asleep) sl,avg(minute_in_bed) bed
      FROM {src('sleep_daily_summary')} WHERE lower(cast(is_main_sleep as string)) in ('true','1')
      GROUP BY 1,2 HAVING count(*)=1),
    sleep2 AS (
      SELECT person_id,sleep_date dt,avg(total_minute_asleep) xs,avg(total_time_in_bed) xb,
        avg(datetime_diff(sleep_start_time,datetime(sleep_date),MINUTE)) onset,
        avg(datetime_diff(sleep_end_time,datetime(sleep_date),MINUTE)) finish
      FROM {src('sleep_daily_summary_ext')} WHERE lower(cast(is_main_sleep as string)) in ('true','1')
      GROUP BY 1,2 HAVING count(*)=1)
    SELECT pid,colon,both,near,age,female,extract(year from idx) yr,extract(month from idx) mo,
      to_json_string(array_agg(struct(rel,st,coverage,sl,bed,xs,xb,onset,finish) order by rel)) days_json
    FROM grid LEFT JOIN act USING(person_id,dt) LEFT JOIN pulse USING(person_id,dt)
    LEFT JOIN sleep1 USING(person_id,dt) LEFT JOIN sleep2 USING(person_id,dt)
    GROUP BY 1,2,3,4,5,6,7,8"""
def consume(rows):
    import pandas as pd
    p=pd.DataFrame.from_records([dict(r.items()) for r in rows])
    if (len(p)!=rows.total_rows or p.empty or p.pid.isna().any() or p.pid.dtype.kind!='i'
        or p.pid.duplicated().any() or not p[['colon','near','both']].isin([0,1]).all().all()
        or (p.both>p.colon).any() or not p.age.between(18,88).all() or not p.mo.between(1,12).all()
        or any([r['rel'] for r in json.loads(j)]!=list(range(-35,8)) for j in p.days_json)):
        raise ValueError('timeline')
    folder=q.OUT/'endo21'
    folder.mkdir(exist_ok=False)
    meta=dict(source=q.digest(q.OUT/'endo21.sql'),code=q.digest(Path(__file__)))
    for name,mask in [('dev',p.pid.mod(10)<7),('reserved',p.pid.mod(10)>=7)]:
        f=folder/(name+'.csv')
        p.loc[mask].sort_values('pid').to_csv(f,index=False)
        meta[name]=q.digest(f)
    q.write(folder/'qc.json',meta)
    print('D21_ACQUIRED')
if __name__=='__main__':
    if q.digest(q.OUT/'map21.json')!='44a1ee3c0accc1943ab9add29a1f3d04b8938de1361d24b0815250ca68d03753':raise ValueError('map')
    q.execute('endo21',sql,consume,q.ALLOW,FIELDS,sys.argv[1:]==['--paid'])
