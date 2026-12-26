"""One additional prospective question. Infer the sign from a structural perturbation."""
from codas.core.d22_loop import Q,PROBE,get,form,hashlib,Path,sys,json,review
from codas.core.zone_operator import check
THEME="""New question about disagreement of two different intensity summaries. Choose a meaningful activity reference and tolerance in minutes to challenge the measurement. For each day subtract activity reference and tolerance from raw minutes in Fat Burn plus Cardio plus Peak. mv means fairly plus very active minutes, lt means lightly active minutes, halfLT means half of those lightly active minutes. These are also vendor measures and are not ground truth. No cut is a clinical guideline. Choose which nuisance to challenge as well. Report only choices. Signs are computed from the formula at fixed activity and pulse, allowing reclassification."""
def generate(root,live=False):
    pool={};hashes={}
    for i in [0,1]:
        for j,(mode,idea) in enumerate([('day','fraction of days on which that difference is nonnegative'),('excess','average positive part of that difference in minutes')]):
            k=f'T{i}{j}';seed=22500+i*10+j
            f=root/'model'/(k+'.json')
            if not live and not f.exists():raise ValueError('missing')
            r=get(root/'model',k,i,seed,Q.split('Select a summary')[0]+THEME+'\nTarget: '+idea,
                form(dict(anchor='mv lt halfLT',tolerance='15 30 60',rival='activity coverage trend'),seed))
            expr='_'.join([mode,r['anchor'],r['tolerance']])
            sign=check(expr)
            pool[k]=dict(r,expression=expr,direction=sign,probe=PROBE[r['rival']],
                prediction=idea+' changes more positively in A than B' if sign==1 else 'negative change contrast')
            hashes[k]=hashlib.sha256(f.read_bytes()).hexdigest()
    return dict(pool=pool,hashes=hashes)
if __name__=='__main__':
    root=Path(sys.argv[1])
    d=generate(root,True)
    (root/'transfer.json').open('x').write(json.dumps(d,indent=2))
    print(d['pool'])
