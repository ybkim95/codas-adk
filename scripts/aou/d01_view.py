"""Aggregate only. Each estimate is based on at least 100 people."""
from scripts.aou.v104_measure import ROOT
import json,sys
r=json.loads((ROOT.parent/'discovery_d01/aggregate.json').read_text())
print('D01',r['elapsed'],r['measure_seconds'],r['development_n'],r['internal_n'],r['clinical_dev_n'],r['internal_clinical'])
keys=sorted(r['results'])
print('ID dev/rho strict internal/rho strict clinical beta p Holm gain low high mae sign sens')
def b(x):
    return '-' if x is None else str(round(x,4))
for k in keys[int(sys.argv[1]):int(sys.argv[1])+int(sys.argv[2])]:
    z=r['results'][k]
    c=z['clinical']
    prefix=[k]
    for name in ('dev','internal'):
        x,y=z[name]
        prefix.extend([x['n'],b(x['rho']),b(y['rho']),int(x['ok'] and y['ok'])])
    print(*prefix,c['n'],*( [b(c['beta']),b(c['p']),b(z['holm'])]+[b(c['perf'][q]) for q in ('gain','low','high','mae')]+
        [int(c['direction']),sum(c['sensitivity'].values())] if c['tested'] else [c.get('reason','support')]))
