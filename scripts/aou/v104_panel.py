"""Discovery-only HbA1c timeline. Run inside the approved Workbench VM."""
import sys, hashlib, json, os
import pandas as pd
import numpy as np
if __package__:
    from .v104_live import ROOT, source, execute, write
else:
    from v104_live import ROOT, source, execute, write

TOKEN="MOD(FARM_FINGERPRINT(CONCAT('104a:',CAST(person_id AS STRING))),4503599627370496)"
def base(d):
    return f"""WITH activity AS (
      SELECT person_id,date day0,avg(steps) steps,avg(very_active_minutes) va,
      avg(fairly_active_minutes) fa,avg(lightly_active_minutes) la,avg(sedentary_minutes) sed
      FROM {source(d,"activity_summary","date,steps,very_active_minutes,fairly_active_minutes,lightly_active_minutes,sedentary_minutes")}
      WHERE steps BETWEEN 100 AND 45000 GROUP BY 1,2
    ), first_wear AS (SELECT person_id,min(day0) first_day FROM activity GROUP BY 1),
    lab AS (
      SELECT person_id,first_day,measurement_date dt,avg(value_as_number) hba1c,
        count(*) copies,max(value_as_number)-min(value_as_number) spread
      FROM {source(d,'measurement','measurement_date,measurement_concept_id,unit_concept_id,value_as_number')}
      JOIN first_wear USING(person_id)
      WHERE measurement_concept_id=3004410 AND unit_concept_id IN (8554,8737,9225)
        AND value_as_number BETWEEN 3 AND 20 AND date_diff(measurement_date,first_day,DAY)>=90
      GROUP BY 1,2,3
    ), seq AS (
      SELECT *,lag(dt) OVER (PARTITION BY person_id ORDER BY dt) prev_dt FROM lab
    ), locked AS (
      SELECT person_id,dt idx,prev_dt FROM seq
      WHERE date_diff(dt,prev_dt,DAY)>14
      QUALIFY row_number() OVER (PARTITION BY person_id ORDER BY dt)=1
    ), eligible AS (
      SELECT l.person_id,l.idx,l.prev_dt,
        countif(day0>=date_sub(idx,INTERVAL 90 DAY) AND day0<idx) AS days_now,
        countif(day0>=date_sub(prev_dt,INTERVAL 90 DAY) AND day0<prev_dt) AS days_prev
      FROM locked l LEFT JOIN activity USING(person_id)
      GROUP BY 1,2,3
    )"""

def panel(d):
    return base(d)+f""",
    windows AS (SELECT person_id,dt FROM lab JOIN locked USING(person_id) WHERE dt<=idx),
    act AS (
      SELECT person_id,dt,count(*) act_days,avg(steps) act_steps_mean,avg(va) act_very_active_minutes_mean,
        avg(fa) act_fairly_active_minutes_mean,avg(la) act_lightly_active_minutes_mean,
        avg(sed) act_sedentary_minutes_mean FROM windows JOIN activity USING(person_id)
      WHERE date_diff(dt,day0,DAY) BETWEEN 1 AND 90 GROUP BY 1,2
    ), zones AS (
      SELECT person_id,date day0,zone_name,avg(minute_in_zone) mins
      FROM {source(d,"heart_rate_summary","date,zone_name,minute_in_zone")}
      WHERE minute_in_zone BETWEEN 0 AND 1440 GROUP BY 1,2,3
    ), hr AS (
      SELECT person_id,dt,countif(zone_name='Fat Burn') hrfatburn_days,
        avg(IF(zone_name='Fat Burn',mins,NULL)) hrfatburn_minute_in_zone_mean,
        avg(IF(zone_name='Cardio',mins,NULL)) hrcardio_minute_in_zone_mean,
        avg(IF(zone_name='Peak',mins,NULL)) hrpeak_minute_in_zone_mean,
        avg(IF(zone_name='Out of Range',mins,NULL)) hroutof_minute_in_zone_mean
      FROM windows JOIN zones USING(person_id) WHERE date_diff(dt,day0,DAY) BETWEEN 1 AND 90 GROUP BY 1,2
    ), sleep_day AS (
      SELECT person_id,sleep_date,avg(minute_asleep) sl,avg(minute_in_bed) bed
      FROM {source(d,"sleep_daily_summary","sleep_date,is_main_sleep,minute_asleep,minute_in_bed")}
      WHERE lower(cast(is_main_sleep as string)) in ('true','1') AND minute_asleep BETWEEN 180 AND 960 GROUP BY 1,2
    ), sl AS (
      SELECT person_id,dt,avg(sl) mainsleep_minute_asleep_mean,avg(bed) mainsleep_minute_in_bed_mean,
        count(*) sleep_days,stddev_samp(sl) sleep_variability FROM windows JOIN sleep_day USING(person_id)
      WHERE date_diff(dt,sleep_date,DAY) BETWEEN 1 AND 90 GROUP BY 1,2
    ), bmi AS (
      SELECT person_id,array_agg(v order by md desc limit 1)[offset(0)] bmi_cov FROM (
      SELECT person_id,measurement_date md,avg(value_as_number) v FROM locked JOIN
        {source(d,"measurement","measurement_date,measurement_concept_id,unit_concept_id,value_as_number")} USING(person_id)
      WHERE measurement_concept_id=3038553 AND unit_concept_id=9531 AND value_as_number BETWEEN 12 AND 80
        AND date_diff(idx,measurement_date,DAY) BETWEEN 1 AND 365 GROUP BY 1,2) GROUP BY 1
    ), atc AS (
      SELECT DISTINCT concept_code code,descendant_concept_id drug_concept_id
      FROM `{d}.concept` c JOIN `{d}.concept_ancestor` a ON a.ancestor_concept_id=c.concept_id
      WHERE vocabulary_id='ATC' AND concept_code IN ('A10','C02','C03','C07','C08','C09','C10AA')
        AND invalid_reason IS NULL
    ), meds AS (
      SELECT person_id,max(IF(code='A10',1,0)) glu,max(IF(code='C07',1,0)) bb,
      max(IF(code IN ('C02','C03','C07','C08','C09'),1,0)) bp,max(IF(code='C10AA',1,0)) stat
      FROM locked JOIN {source(d,"drug_exposure","drug_exposure_start_date,drug_concept_id")} USING(person_id)
      JOIN atc USING(drug_concept_id) WHERE date_diff(idx,drug_exposure_start_date,DAY) BETWEEN 1 AND 365 GROUP BY 1
    ), visits AS (
      SELECT person_id,count(distinct visit_start_date) vis FROM locked JOIN
        {source(d,"visit_occurrence","visit_start_date")} USING(person_id)
        WHERE date_diff(idx,visit_start_date,DAY) BETWEEN 1 AND 365 GROUP BY 1
    ), dev AS (
      SELECT person_id,count(distinct device_type) device_types FROM locked JOIN
        {source(d,"ds_fitbit_device","device_date,device_type")} USING(person_id)
        WHERE date_diff(idx,device_date,DAY) BETWEEN 1 AND 112 GROUP BY 1
    )
    SELECT {TOKEN} person_index,date_diff(dt,first_day,DAY) days_from_start,
      date_diff(idx,first_day,DAY) locked_day,hba1c,copies,spread,
      IF(dt=idx,SAFE_DIVIDE(date_diff(dt,DATE(birth_datetime),DAY),365.25),NULL) age,
      CASE sex_at_birth_concept_id WHEN 45878463 THEN 1 WHEN 45880669 THEN 0 END female,
      IF(dt=idx,bmi_cov,NULL) bmi_cov,IF(dt=idx,coalesce(vis,0),NULL) ehr_visits,
      IF(dt=idx,coalesce(glu,0),NULL) glucose_lowering_use,IF(dt=idx,coalesce(bb,0),NULL) beta_blocker_use,
      IF(dt=idx,coalesce(bp,0),NULL) antihypertensive_use,IF(dt=idx,coalesce(stat,0),NULL) statin_use,
      IF(dt=idx,device_types,NULL) device_types,
      IF(act_days>=30,1,0) index_wear_ok,1 discovery_timeline_v1,
      act.* EXCEPT(person_id,dt),hr.* EXCEPT(person_id,dt),sl.* EXCEPT(person_id,dt)
    FROM lab JOIN eligible USING(person_id)
    LEFT JOIN {source(d,'person','birth_datetime,sex_at_birth_concept_id')} USING(person_id)
    LEFT JOIN act USING(person_id,dt) LEFT JOIN hr USING(person_id,dt) LEFT JOIN sl USING(person_id,dt)
    LEFT JOIN bmi USING(person_id) LEFT JOIN meds USING(person_id) LEFT JOIN visits USING(person_id)
    LEFT JOIN dev USING(person_id)
    WHERE dt<=date_add(idx,INTERVAL 210 DAY)"""

def eligibility(p):
    p=p.sort_values(['person_index','days_from_start']).copy()
    if p.duplicated(['person_index','days_from_start']).any():
        raise ValueError("duplicate timeline row")
    key=p.person_index
    lag=p.groupby(key).days_from_start.diff()
    first=p[lag>14].drop_duplicates('person_index')
    if len(first)!=key.nunique() or not first.days_from_start.eq(first.locked_day).all():
        raise ValueError("inconsistent first index")
    ix=p.days_from_start.eq(p.locked_day)
    p['wear_ok']=p.index_wear_ok.eq(1)&p.groupby(key).index_wear_ok.shift().eq(1)
    p['zone_ok']=p.hrfatburn_days.ge(14)&p.groupby(key).hrfatburn_days.shift().ge(14)
    p['label']=(p.days_from_start-p.locked_day).between(150,210).groupby(key).transform('any')
    return p.loc[ix].set_index('person_index')
def consume(rows):
    p=pd.DataFrame.from_records([dict(r.items()) for r in rows])
    e=eligibility(p)
    f=ROOT/'v7_hba1c.timeline.csv'
    p.to_csv(f,index=False)
    s=e[e.wear_ok]
    observed=s[s.label]
    print('clinical, labeled, wear, wear+labeled, +zone support',
          *[int(x)//50*50 if x>=100 else 'masked' for x in (len(e),e.label.sum(),len(s),len(observed),observed.zone_ok.sum())])
    print('counts rounded down to 50')
    for name in ['bmi_cov','female','age','mainsleep_minute_asleep_mean','hrfatburn_minute_in_zone_mean','device_types']:
        if len(s)>=100:
            print(name,'coverage band %',int(s[name].notna().mean()*10)*10)
    for name in ['ehr_visits','glucose_lowering_use','beta_blocker_use','antihypertensive_use','statin_use']:
        if len(s)>=100:
            print(name,'recorded positive band %',int(s[name].gt(0).mean()*10)*10)
    if not (len(observed)>=200 and observed.zone_ok.sum()>=100 and s.bmi_cov.notna().mean()>=.2
            and s.ehr_visits.gt(0).mean()>=.2 and s.glucose_lowering_use.sum()>=20
            and s.beta_blocker_use.sum()>=20 and s.female.notna().mean()>.5):
        raise RuntimeError("quality floor not met")
    write(ROOT/'panel_ok.json',dict(n=len(e),sensor=len(s),labeled=len(observed),
        same_day_conflict_people=int(p.loc[p.spread>.5,'person_index'].nunique()),
        sha=hashlib.sha256(f.read_bytes()).hexdigest()))
    print("PANEL_QC_OK")
def read_panel():
    f=ROOT/'v7_hba1c.timeline.csv'
    if hashlib.sha256(f.read_bytes()).hexdigest()!=json.loads((ROOT/'panel_ok.json').read_text())['sha']:
        raise ValueError("panel changed")
    return pd.read_csv(f)
if __name__=="__main__":
    units=json.loads((ROOT/'units.json').read_text())
    assert {(r['id'],r['unit']) for r in units if r['item'].startswith('3004410')} >= {(8554,'%'),(8737,'%{of\x27HGB}'),(9225,'%{HbA1c}')}
    assert {r['unit'] for r in units if r['item']=='ATC' and r['id']==1}==set('C02 C03 C07 C08 C09 C10AA A10'.split())
    execute('panel2',panel,consume,paid=sys.argv[1:]==['--paid'])
