"""CoDaS D01 local proposal engine. Only public literature and operator definitions."""
from pathlib import Path
import json, time, urllib.request
PRIOR="""P1 Nature 2026 doi 10.1038/s41586-026-10179-2 WEAR-ME wearable and blood biomarkers predict HOMA-IR. This is not longitudinal HbA1c.
P2 Nature Communications 2026 doi 10.1038/s41467-026-78529-2 All of Us multi-window step volume, peak cadence, HR per step and disease. These simple summaries are important competitors. Same data source.
P3 PMID 42969108 All of Us variability in sleep timing and duration associated with incident cardiometabolic disease. Clock hours below are NOT sleep or sleep stages.
P4 Diabetes Care 10.2337/dc25-2095 UKB and NHANES activity timing associations depend on amount adjustment. Afternoon-evening associations with glycemia weak in NHANES.
P5 PMID 41839809 All of Us HR phase associated with chronotype and metabolic phenotypes. Clock proxies cannot identify circadian phase or cause.
P6 PMID 40823628 Resting HR estimates sensitive to behavioral context. Wrist pulse is not ECG or HRV."""
METRICS=dict(night='mean HR during observed quiet minutes 00-06',day='mean HR during observed quiet minutes 10-16',
 dip='day minus night quiet HR',evening='18-24 fraction of observed daily steps',late='15-24 fraction of observed daily steps',
 spread='one minus resultant length of daily step clock angles, high is dispersed',
 brisk='fraction of observed steps at cadence >=100',burst='top 30 minute step sum / total steps',
 peak='mean cadence of 30 highest minutes',volume='total observed steps',floor='10th percentile of quiet HR',
 strain='mean HR at cadence 60 to 99 minus quiet daytime HR')
FOCUS=['autonomic regulation and metabolic stress','decoupling of activity distribution and cardiovascular demands','clock regularity and behavior timing']
OPS=['median','iqr','change','coupling']
def prompt(theme):
    return f"""You are CoDaS. Propose exactly 4 testable incremental prediction hypotheses for future HbA1c 180 days after an index lab, conditional on lab history, BMI, medication, visits, activity, sleep, raw heart rate, cadence, coverage. Your focus is {theme}. Seek high-value nontrivial mechanisms. No outcome data. Cite only one P code per proposal.
{PRIOR}
Available daily signals measured in the prior 112 days: {json.dumps(METRICS)}. Quiet means <=5 observed steps/min. Use only given signal keys. For each proposal pick one operator: median (typical day), iqr (within-person dispersion), change (last minus first 56-day medians), coupling (within-person same-day Spearman of signals a and b). For noncoupling b must be none. Avoid median volume or median peak (in baseline). Use 4 different expressions and at least one coupling. sign is +1 if a larger resulting value predicts higher HbA1c, -1 otherwise. Provide one concise mechanistic prediction and a concrete rival explanation. Do not assume novelty, causality, sleep or wear from inactivity."""
def schema():
    prop={k:dict(type='string',enum=list(v)) for k,v in dict(a=METRICS,b=[*METRICS,'none'],op=OPS,prior=[f'P{i}' for i in range(1,7)]).items()}
    prop.update(sign=dict(type='integer',enum=[-1,1]),mechanism=dict(type='string'),rival=dict(type='string'))
    return dict(type='array',minItems=4,maxItems=4,items=dict(type='object',properties=prop,required=list(prop),additionalProperties=False))
def call(path,model,seed,query,form):
    if path.exists(): raise FileExistsError(path)
    body=dict(model=model,prompt=query,format=form,think=False,stream=False,keep_alive='1m',
              options=dict(seed=seed,temperature=0.65,num_predict=1800,num_ctx=6144))
    start=time.time()
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req=urllib.request.Request('http://127.0.0.1:11434/api/generate',json.dumps(body).encode(),{'Content-Type':'application/json'})
    with opener.open(req,timeout=320) as response:
        r=json.load(response)
    r.pop('context',None)
    path.open('x').write(json.dumps(dict(start=start,end=time.time(),request=body,result=r),indent=2))
    print(path.name,r['done_reason'],r['eval_count'],round(time.time()-start,2),flush=True)
if __name__=='__main__':
    import sys
    base=Path(sys.argv[1])
    for m,model in enumerate(['qwen3.5:9b','gemma3:12b']):
        for i,theme in enumerate(FOCUS):
            call(base/f'proposal{m}{i}.json',model,10500+m*10+i,prompt(theme),schema())
