"""Six-endpoint independent-timeline discovery panel. Separate from 104 and D01."""
import json,sys,os
import numpy as np
import pandas as pd
if __package__:
    from .d02_cost import OUT,execute
else:
    from d02_cost import OUT,execute
from scripts.aou.v104_live import source,write
from scripts.aou.v104_summary import band
TARGETS={'SBP':('8480-6','mm[Hg]',65,250),'DBP':('8462-4','mm[Hg]',30,160),
         'BMI':('39156-5','kg/m2',12,80),'glucose':('2345-7','mg/dL',30,600),
         'HDL':('2085-9','mg/dL',10,150),'TG':('2571-8','mg/dL',20,1500)}
def sql(d):
    pairs=' UNION ALL '.join(f"SELECT '{code}' loinc,'{unit}' ucum,'{name}' trait,{lo} lo,{hi} hi"
        for name,(code,unit,lo,hi) in TARGETS.items())
    return f"""WITH targets AS ({pairs}),
    act AS (SELECT person_id,date day0,avg(steps) st
         FROM {source(d,'activity_summary','date,steps')}
         WHERE steps BETWEEN 100 AND 45000 GROUP BY 1,2),
    startday AS (SELECT person_id,min(day0) first_day FROM act GROUP BY 1),
    lab AS (
        SELECT m.person_id,measurement_date dt,trait,avg(value_as_number) val,count(*) copies
        FROM {source(d,'measurement','measurement_date,measurement_concept_id,unit_concept_id,value_as_number')} m
        JOIN startday s USING(person_id)
        JOIN `{d}.concept` c ON c.concept_id=measurement_concept_id AND c.vocabulary_id='LOINC'
            AND c.standard_concept='S' AND c.domain_id='Measurement'
        JOIN `{d}.concept` u ON u.concept_id=unit_concept_id AND u.vocabulary_id='UCUM'
        JOIN targets ON c.concept_code=loinc AND u.concept_code=ucum
        WHERE value_as_number BETWEEN lo AND hi GROUP BY 1,2,3),
    seq AS (SELECT l.*,first_day,lag(dt) over w prev,lag(val) over w prior_val FROM lab l
            JOIN startday USING(person_id) WINDOW w AS (PARTITION BY person_id,trait ORDER BY dt)),
    ix AS (SELECT person_id,trait,dt idx,val current_val,prior_val,copies,date_diff(dt,prev,DAY) gap
        FROM seq WHERE date_diff(dt,first_day,DAY)>=112 AND date_diff(dt,prev,DAY)>14
        QUALIFY row_number() OVER (PARTITION BY person_id,trait ORDER BY dt)=1),
    target AS (
        SELECT person_id,trait,l.val y FROM ix i JOIN lab l USING(person_id,trait)
        WHERE date_diff(l.dt,i.idx,DAY) BETWEEN 150 AND 210
        QUALIFY row_number() OVER (PARTITION BY person_id,trait ORDER BY abs(date_diff(l.dt,i.idx,DAY)-180),l.dt)=1),
    sl AS (SELECT person_id,sleep_date day0,avg(minute_asleep) mins,
        avg(IF(minute_in_bed BETWEEN minute_asleep AND 1100,minute_asleep/minute_in_bed,NULL)) eff
      FROM {source(d,'sleep_daily_summary','sleep_date,minute_asleep,minute_in_bed,is_main_sleep')}
      WHERE lower(cast(is_main_sleep as string)) in ('true','1') AND minute_asleep BETWEEN 180 AND 960 GROUP BY 1,2),
    daily AS (SELECT person_id,day0,st,mins,eff FROM act FULL OUTER JOIN sl USING(person_id,day0)),
    windows AS (SELECT person_id,trait,TO_JSON_STRING(array_agg(struct(date_diff(idx,day0,DAY) AS lagday,
        round(st,1) AS st,round(mins,1) AS sl,round(eff,5) AS eff))) days_json
        FROM ix JOIN daily USING(person_id) WHERE date_diff(idx,day0,DAY) BETWEEN 1 AND 112 GROUP BY 1,2),
    atc AS (
        SELECT DISTINCT concept_code cd,descendant_concept_id drug_concept_id
        FROM `{d}.concept` c JOIN `{d}.concept_ancestor` a ON a.ancestor_concept_id=c.concept_id
        WHERE vocabulary_id='ATC' AND concept_code IN ('A10','C02','C03','C07','C08','C09','C10AA')
        AND invalid_reason IS NULL),
    meds AS (SELECT person_id,trait,max(IF(cd='A10',1,0)) glu,max(IF(cd='C10AA',1,0)) stat,
        max(IF(cd IN ('C02','C03','C07','C08','C09'),1,0)) bp
        FROM ix JOIN {source(d,'drug_exposure','drug_exposure_start_date,drug_concept_id')} USING(person_id)
        JOIN atc USING(drug_concept_id) WHERE date_diff(idx,drug_exposure_start_date,DAY) BETWEEN 1 AND 365 GROUP BY 1,2),
    visits AS (SELECT person_id,trait,count(distinct visit_start_date) vis FROM ix JOIN
        {source(d,'visit_occurrence','visit_start_date')} USING(person_id)
        WHERE date_diff(idx,visit_start_date,DAY) BETWEEN 1 AND 365 GROUP BY 1,2),
    mass AS (SELECT person_id,ix.trait,array_agg(l.val order by dt desc limit 1)[offset(0)] bmi
        FROM ix JOIN lab l USING(person_id) WHERE l.trait='BMI' AND date_diff(idx,dt,DAY) BETWEEN 1 AND 365 GROUP BY 1,2)
    SELECT FARM_FINGERPRINT(CONCAT('D04:',CAST(person_id AS STRING))) pid,
        trait,current_val,prior_val,gap,copies,
        date_diff(idx,date(birth_datetime),DAY)/365.25 age,
        CASE sex_at_birth_concept_id WHEN 45878463 THEN 1 WHEN 45880669 THEN 0 END female,
        coalesce(glu,0) glu,coalesce(stat,0) stat,coalesce(bp,0) bp,coalesce(vis,0) vis,bmi,days_json,y
    FROM ix JOIN {source(d,'person','birth_datetime,sex_at_birth_concept_id')} USING(person_id)
    LEFT JOIN windows USING(person_id,trait) LEFT JOIN target USING(person_id,trait)
    LEFT JOIN mass USING(person_id,trait) LEFT JOIN meds USING(person_id,trait) LEFT JOIN visits USING(person_id,trait)"""
def parse_days(raw):
    a=np.full((3,112),np.nan)
    if not isinstance(raw,str): return a
    seen=set()
    for r in json.loads(raw):
        i=r['lagday']
        if i in seen or not 1<=i<=112: raise ValueError('ambiguous day')
        seen.add(i)
        a[:,112-i]=[r['st'],r['sl'],r['eff']]
    return a
def summarize(p):
    if p.duplicated(['pid','trait']).any() or set(p.trait)-set(TARGETS) or not p.gap.gt(14).all(): raise ValueError('timeline')
    if p[['current_val','prior_val','pid']].isna().any().any(): raise ValueError('missing')
    if any(p[c].mean()<.02 for c in ['bp','glu','stat']) or p.female.notna().mean()<.8 or p.vis.gt(0).mean()<.2:
        raise ValueError('clinical coverage')
    for t,g in p.groupby('trait'):
        if len(g)<100: continue
        days=np.array([parse_days(raw) for raw in g.days_json])
        obs=np.isfinite(days[:,:2])
        st=obs[:,0].reshape(len(g),2,56).sum(2).min(1)>=14
        both=obs.all(1).reshape(len(g),2,56).sum(2).min(1)>=14
        has=g.y.notna().to_numpy()
        print(t,*map(band,[len(g),st.sum(),(st&has).sum(),both.sum(),(both&has).sum()]),flush=True)
def consume(rows):
    p=pd.DataFrame.from_records([dict(r.items()) for r in rows])
    if len(p)!=rows.total_rows: raise ValueError('count')
    root=OUT/'panel'
    root.mkdir(exist_ok=False)
    for sub,mask in [('dev',p.pid.mod(10)<7),('reserved',p.pid.mod(10)>=7)]:
        p.loc[mask].to_csv(root/(sub+'.csv'),index=False)
    if p.pid.isna().any() or p.pid.dtype.kind!='i': raise ValueError('PID')
    summarize(p)
    from scripts.aou.v104_measure import digest
    write(root/'qc.json',dict(source=digest(OUT/'panel.sql'),dev=digest(root/'dev.csv'),script=digest(__file_path())))
def __file_path():
    from pathlib import Path
    return Path(__file__)
if __name__=='__main__': execute('panel',sql,consume,sys.argv[1:]==['--paid'])
