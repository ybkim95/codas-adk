"""Offline audit of locally stored model calls. No Workbench connection or new model inference."""
import csv,json,sys,hashlib,html
from pathlib import Path
from jsonschema import Draft202012Validator
def rows(f):
    with f.open() as stream:return list(csv.DictReader(stream))
def audit(base,*,version='D18',attempt_version='D17',expected=(131,125)):
    log=rows(base/f'model_calls_{version}.csv')
    proposals=rows(base/f'attempts_{attempt_version}.csv')
    times=[]
    links={r['file']:[] for r in log}
    if len(log)!=len(links) or (len(log),len(proposals))!=expected:raise ValueError('counts')
    for prop in proposals:
        name=prop['source']
        path=prop['run']+'/'+('model/' if '/' not in name else '')+name
        links[path].append(prop)
    data=[]
    for row in log:
        f=base/row['file']
        if hashlib.sha256(f.read_bytes()).hexdigest()!=row['sha']:raise ValueError('receipt')
        v=json.loads(f.read_text())
        req,res=v['request'],v['result']
        if not (req['model']==row['model']==res['model'] and res['done'] and res['done_reason']=='stop'
                and v['start']==float(row['started']) and v['end']==float(row['finished']) and v['start']<v['end']
                and res['prompt_eval_count']==int(row['prompt_tokens']) and res['eval_count']==int(row['response_tokens'])):
            raise ValueError('mismatch')
        if times and v['start']<times[-1][0]:raise ValueError('order')
        times.append((v['start'],v['end']))
        response=json.loads(res['response'])
        issues=[str(e.json_path) for e in Draft202012Validator(req['format']).iter_errors(response)]
        def empties(a):
            if type(a) is list:return sum(empties(v) for v in a)
            if type(a) is dict:return sum(empties(v) for v in a.values())
            return int(a is None or type(a) is str and not a.strip())
        data.append(dict(path=row['file'],model=res['model'],seed=req['options'].get('seed'),
            seconds=v['end']-v['start'],prompt=req['prompt'],response=response,sha=row['sha'],
            proposals=links[row['file']],issues=issues,blank=empties(response)))
    end=0
    active=0
    for a,b in times:
        active+=max(0,b-max(end,a))
        end=max(end,b)
    stats=dict(calls=len(log),slots=len(proposals),proposal_calls=sum(bool(a) for a in links.values()),
        effects=sum(p['effect_estimated']=='True' for p in proposals),
        sum_s=sum(b-a for a,b in times),active_s=active,span_s=end-times[0][0],
        prompt=sum(int(r['prompt_tokens']) for r in log),response=sum(int(r['response_tokens']) for r in log),
        schema_errors=[r['path'] for r in data if r['issues']],blank_fields=[r['path'] for r in data if r['blank']])
    return data,stats
def render(data,stats,*,version='D18'):
    out=['''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CoDaS 실행 기록</title><style>
body{font:16px/1.6 system-ui;color:#123640;background:#f0f6f5;margin:0}main{max-width:1040px;margin:auto;padding:24px}summary{cursor:pointer;padding:12px;color:#135b51;font-weight:600}details{background:white;margin:9px auto;border:1px solid #c7dad8;border-radius:8px}section{padding:0 18px 18px}pre{font:14px/1.5 monospace;white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6f8;padding:15px}input,select{font:inherit;padding:6px;max-width:100%}nav{padding:12px 0;position:sticky;top:0;background:#f0f6f5}a{color:#11675e}small{color:#516971}strong{color:#a24020}</style>
<main><a href="Discovery_ko.html">← 분석 대시보드</a><h1>로컬 모델이 받은 질문과 반환한 답</h1>
<p>보존된 D01~VERSION 호출을 시간순으로 열람할 수 있다. 이전 버전 원본과 Workbench 내부 도구 호출 전체는 포함하지 않는다. 기록을 펼치면 제안별 처리 결과와 모델 입력·출력이 나온다. 형식 검사는 과학적 타당성을 보장하지 않는다.</p>''',
    f"""<b>{stats['calls']}회 · 호출 시간 합 {stats['sum_s']:,.2f}초 · 제안 {stats['slots']}건 · 효과 추정 {stats['effects']}건</b>
    <p>입력 {stats['prompt']:,}토큰과 출력 {stats['response']:,}토큰. 스키마 위반 {len(stats['schema_errors'])}회, 빈 필드가 있는 응답 {len(stats['blank_fields'])}회. 모든 원본 해시를 대조했다.</p>""",
    '''<nav><input id="term" placeholder="D18, P12, PHQ, 모델명 검색" aria-label="검색"> <select id="kind" aria-label="필터"><option value="">모든 호출</option><option value="proposal">제안과 연결된 호출</option><option value="effect">효과를 추정한 제안 포함</option><option value="flag">형식 또는 빈칸 경고</option></select>　<span id="count"></span></nav>''']
    esc=html.escape
    for i,r in enumerate(data,1):
        ps=r['proposals']
        tag='proposal' if ps else 'other'
        if any(p['effect_estimated']=='True' for p in ps):tag+=' effect'
        warn=''
        if r['blank'] or r['issues']:tag+=' flag';warn=' <strong>형식 또는 빈칸 확인</strong>'
        out.append(f"""<details data-tags="{tag}"><summary>{i:03}　{esc(r['path'])}　·　{esc(r['model'])}　·　{r['seconds']:.2f}초{warn}</summary><section>""")
        for p in ps:
            out.append('<div>'+esc('　·　'.join(p[k] for k in ['id','endpoint','expression','decision']))+'</div>')
        out.append(f"""<h3>입력</h3><pre>{esc(r['prompt'])}</pre><h3>응답</h3><pre>{esc(json.dumps(r['response'],ensure_ascii=False,indent=2))}</pre>
        <a href="{esc(r['path'])}">원본과 요청 설정</a>　<small style="overflow-wrap:anywhere">{r['sha']}</small></section></details>""")
    return ''.join(out).replace('D01~VERSION 호출','D01~'+version+' 호출')+'''</main><script>
const q=document.getElementById('term'),k=document.getElementById('kind');
function show(){let n=0;for(const e of document.querySelectorAll('details')){e.hidden=!e.dataset.tags.includes(k.value)||!e.textContent.toLowerCase().includes(q.value.toLowerCase());if(!e.hidden)n++}document.getElementById('count').textContent=n+'회'}
q.oninput=k.onchange=show;show()</script></html>'''
if __name__=='__main__':
    base=Path(sys.argv[1])
    d,t=audit(base)
    print(t)
    (base/'D18/lineage.json').write_text(json.dumps(t,indent=2))
    (base/'Trajectory_ko.html').write_text(render(d,t))
