"""Outcome-blind diversity repair. Never consumes any research records."""
import sys,json
from pathlib import Path
from codas.core.d01_propose import call,prompt,schema,FOCUS
def run(base):
    prior=[]
    for path in sorted(base.glob('proposal*.json')):
        source=json.loads(path.read_text())
        for h in json.loads(source['result']['response']):
            prior.append([h['op'],h['a'],h['b']])
    if len(prior)!=24:
        raise ValueError('check generation')
    form=schema()
    props=form['items']['properties']
    props['b']['enum']=['none']
    props['op']['enum']=['change','iqr','median']
    props['sign']['enum']=[1,-1]
    for m,model in enumerate(['gemma3:12b','qwen3.5:9b']):
        query=prompt(FOCUS[2-m]).replace('and at least one coupling','and no coupling')
        query+='\nThe first generation concentrated on coupling. Fill neglected scientifically meaningful noncoupling mechanisms without repeating the first proposals: '+json.dumps(prior)
        call(base/f'diversity{m}.json',model,10600+m,query,form)
if __name__=='__main__':
    run(Path(sys.argv[1]))
