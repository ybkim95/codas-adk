"""Outcome-blind bounded generation. Critic sees compiled semantics only."""
import sys,json,hashlib
from pathlib import Path
from codas.core.d05_loop import get,form
from codas.core.measurement_decision import typed_pool
CARD="""Which quiet-minute pulse measurement is vulnerable to activity context?
PMID 40823628 examined ECG-derived resting HR across behavioral contexts, not our pulse contrast. PMID 32552580 shows wrist pulse accuracy depends on activity. Neither validates our signal. Different sensor delays and unobserved activities can mimic recovery.
Compare time-reversed step patterns within the same participant, equal 4-hour clock block and similar cadence. At a center minute of exactly 0 recorded steps, compare pulse when there was recent movement vs imminent movement. Symmetric quiet buffer on BOTH sides of center with <=5 recorded steps each minute. Immediately outside buffer, active flank on one side, quiet <=5 on other. A generic control uses displaced pulse +/-20 min. Our aim is a meaningful signal resistant to sensor delay and adequate support, not a claim about exercise capacity. Choose delay (number of quiet minutes on EACH side), flank width (minutes), minimum active cadence EACH minute and direction of after-minus-before pulse. Longer delays guard against lag, higher thresholds and long bouts reduce support. Pick one falsifier beyond displaced pulse: symmetric_zero (zero steps entire buffer), phase (match 7-day phase as well), or dose (tighter cadence bins)."""
FIELDS=dict(delay='2 3 4 5',width='1 2',cadence='60 80 100',direction='positive negative',control='symmetric_zero phase dose')
def compile_spec(v):
    if set(v)!=set(FIELDS) or any(v[k] not in FIELDS[k].split() for k in v): raise ValueError('invalid term')
    d,w,c=[int(v[k]) for k in ('delay','width','cadence')]
    z=dict(symmetric_zero='all buffer minutes including center exactly zero',phase='also match relative day modulo seven',dose='match flank mean within the same 10 rather than 20 step/min bin')[v['control']]
    direction=1 if v['direction']=='positive' else -1
    expr=f'center_pulse_after_minus_before(delay={d},width={w},min_spm={c})'
    return dict(expression=expr,direction=direction,delay=d,width=w,cadence=c,control=v['control'],
                definition=f"At 0 steps with {d} quiet minutes each side, pulse (bpm) after {w} minute(s) each >= {c} steps/min minus pulse before the mirrored pattern is "+('above' if direction==1 else 'below')+f' zero. Require same direction when we {z}.')
def run(root, *, replay=False):
    out=root.parent/'selection.json'
    legacy=False
    if out.exists() and not replay:
        raise ValueError('locked run requires explicit replay')
    if replay:
        legacy=hashlib.sha256(out.read_bytes()).hexdigest()=='eacc2cf313b1587786c7edea727ddd88113afd4756139cfe0158270f75abab44'
        saved=json.loads(out.read_text())
        records=saved['hashes']
        expected={f'P{i}{j}.json' for i in range(2) for j in range(3)}
        if saved['ranks']:
            expected.update(f'R{i}{j}.json' for i in range(2) for j in range(2))
        if set(records)!=expected or {p.name for p in root.glob('*.json')}!=expected or any(
            hashlib.sha256((root/k).read_bytes()).hexdigest()!=v for k,v in records.items()):
            raise ValueError('incomplete replay')
    pool={}
    for i in range(2):
        for j,focus in enumerate(['prioritize artifact resistance','prioritize support and low activity comparators','balance specificity and coverage']):
            seed=6100+10*i+j
            k=f'P{i}{j}'
            raw=get(root,k,i,seed,CARD+'\nYour focus: '+focus,form(FIELDS,seed))
            pool[k]=compile_spec(raw)
    unique={}
    for k,v in pool.items(): unique.setdefault(v['expression'],k)
    if not legacy:
        groups=typed_pool(pool)
        unique={expr:rows[0] for expr,rows in groups['eligible'].items()}
    keys=list(unique.values())
    if len(keys)<2:
        report=dict(pool=pool,ranks=[],points={},selected=None,reason='insufficient_uncontested_diversity',
            grouped=groups,hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob('P*.json'))})
        if replay:
            if saved!=report: raise ValueError('receipt mismatch')
        else: out.open('x').write(json.dumps(report,indent=2))
        return report
    if replay and not saved['ranks']: raise ValueError('missing reviews')
    ranks=[]
    for i in [1,0]:
        for j in [0,1]:
            order=keys[::1 if not j else -1]
            seed=6200+10*i+j
            q=CARD+'\nSelect best and runner-up, distinct, balancing specificity, effect and feasible frequency. Only typed summaries, no prior model prose.\n'+json.dumps({k:pool[k]['definition'] for k in order})
            rec=get(root,f'R{i}{j}',i,seed,q,form(dict(first=' '.join(order),second=' '.join(order)),seed))
            ranks.append([rec['first'],rec['second'] if rec['second']!=rec['first'] else None])
    points={k:sum(2*(a==k)+(b==k) for a,b in ranks) for k in keys}
    # Unique top score and endorsement by both reviewers, otherwise abstain.
    best=max(points,key=points.get)
    if list(points.values()).count(points[best])!=1 or not all(any(best in pair for pair in ranks[i:i+2]) for i in [0,2]): best=None
    report=dict(pool=pool,ranks=ranks,points=points,selected=best,hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob('*.json'))})
    if not legacy: report['grouped']=groups
    if out.exists():
        if report!=json.loads(out.read_text()): raise ValueError('receipt mismatch')
    elif replay: raise ValueError("missing selection")
    else: out.open('x').write(json.dumps(report,indent=2))
    print(points,ranks,best,pool.get(best))
    return report
if __name__=='__main__': run(Path(sys.argv[1]))
