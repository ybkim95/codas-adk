"""Keep every raw proposal. Only data-free validated expressions cross into Workbench."""
import json,hashlib,sys
from pathlib import Path
from codas.core.d01_propose import METRICS,OPS
def freeze(base):
    all_rows=[]
    seen={}
    for path in sorted(base.glob('proposal*.json'))+sorted(base.glob('diversity*.json')):
        d=json.loads(path.read_text())
        r=d['result']
        if r['done_reason']!='stop': raise ValueError(path)
        candidates=json.loads(r['response'])
        if len(candidates)!=4: raise ValueError(path)
        for h in candidates:
            op,a,b,sign=(h[k] for k in ('op','a','b','sign'))
            if a not in METRICS or op not in OPS or sign not in (-1,1): raise ValueError(path)
            label=f'D{len(all_rows)+1:02d}'
            key=(op,*sorted((a,b))) if op=='coupling' else (op,a)
            if op=='coupling' and (a==b or b not in METRICS) or op!='coupling' and b!='none':
                decision='invalid_arguments'
            elif key in [('median','volume'),('median','peak')]:
                decision='baseline'
            elif key in seen:
                decision='duplicate_'+seen[key]
            else:
                decision='test'
                seen[key]=label
            all_rows.append(dict(id=label,decision=decision,model=d['request']['model'],source=path.name,
                      sha=hashlib.sha256(path.read_bytes()).hexdigest(),**h))
    if len(all_rows)!=32: raise ValueError(len(all_rows))
    tests=[{k:x[k] for k in ('id','op','a','b','sign')} for x in all_rows if x['decision']=='test']
    return all_rows,tests
if __name__=='__main__':
    dest=Path(sys.argv[1])
    rows,tests=freeze(dest/'model')
    (dest/'generation.json').open('x').write(json.dumps(rows,indent=2)+'\n')
    Path('protocols/d01_expressions.json').open('x').write(json.dumps(tests,indent=2)+'\n')
    print(len(tests),[x['id']+' '+x['op']+' '+x['a']+' '+x['b']+' '+x['decision'] for x in rows])
