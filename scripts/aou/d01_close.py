"""Reconcile safe aggregates with generation receipts. No individual data."""
from pathlib import Path
import json,hashlib,csv,sys
from codas.core.claim_graph import ScientificClaimGraph
from codas.agents.hypothesis_lifecycle import update_belief
from scripts.aou.d01_freeze import freeze
def sha(x):
    return hashlib.sha256(x).hexdigest()
def reconcile(folder):
    rows,tests=freeze(folder/'model')
    if rows!=json.loads((folder/'generation.json').read_text()) or tests!=json.loads(Path('protocols/d01_expressions.json').read_text()):
        raise ValueError('proposal drift')
    arr=[]
    results={}
    for line in (folder/'internal.tsv').read_text().splitlines()[1:]:
        k,*row=line.split()
        arr.append([k]+[int(v) if j in (0,3,4,7,8,16,17) else float(v) for j,v in enumerate(row) if v!='NA'])
    if sha(json.dumps(arr).encode())!='e5b55f8cb8af03a1aa356b3379b2bf6b3513e5aa518716194a79591843026f65':
        raise ValueError('Workbench aggregate mismatch')
    with (folder/'internal.tsv').open() as fp:
        for row in csv.DictReader(fp,delimiter='\t'):
            results[row['id']]={k:float(v) if v!='NA' else None for k,v in row.items() if k!='id'}
    if set(results)!={v['id'] for v in tests}: raise ValueError('family incomplete')
    return rows,results

def close(folder):
    rows,results=reconcile(folder)
    state=dict(outcome_stem='hba1c',analyses=[],rounds=[])
    graph=ScientificClaimGraph(code_commit='34d9ec6')
    trail=[]
    for h in rows:
        k=h['id']
        record=dict(id=k,source=h['source'],call_digest=h['sha'],prior=h['prior'],parse=h['decision'])
        trail.append(record)
        if k not in results: continue
        v=results[k]
        tested=v['p'] is not None
        if tested and (v['holm']<.05 or v['hi']>0): raise ValueError('unreviewed evidence')
        reason=('already in comparator' if not tested else
            'unsupported repeatability' if not v['dev_pass'] else
            'no Holm support or incremental performance vs selected model')
        record.update(reason=reason,clinical_tested=tested,internal_clinical=False)
        name='D01_'+k
        formula=h['op']+'('+h['a']+(','+h['b'] if h['b']!='none' else '')+')'
        for status in ['PROPOSED','UNDER_TEST','CHALLENGED']:
            if status=='CHALLENGED':
                state['analyses'].append(dict(analysis_id=name,tool='multivariable_model' if tested else 'missingness_audit',
                     args={'feature':name},result=dict(evaluable=tested,metrics=v),confounders=['D01_frozen_'+k]))
                state['confounder_columns']=['D01_frozen_'+k]
            res=update_belief(state,feature=name,new_status=status,actor='D01_reconciliation',
                rationale=reason if status=='CHALLENGED' else formula,
                evidence_ref=name if status=='CHALLENGED' else h['sha'] if status=='PROPOSED' else '19b00bf')
            if 'error' in res: raise ValueError(res)
        node=graph.add_claim_node(node_id=name,scientific_question='Does '+formula+' add to 180-day HbA1c prediction?',
             origin='human_ai_codesigned',competing_explanations=['coverage','clinical history'],
             observable_predictions=['signed effect','incremental OOF gain'],required_resolution='aligned_minute_steps_and_hr',
             actual_input_resolution='aligned_minute_steps_and_hr',requested_claim_scope='observed_steps_pulse_distribution_proxy',
             feature_name=name,feature_formula=formula,cohort_and_time_contract=dict(outcome='hba1c',days=180,share='A',protocol='19b00bf'),
             test_family_id='D01_all32',falsification_protocol=['repeatability','adjusted association','incremental performance'],
             falsification_passed=False if tested and v['dev_pass'] else None,has_m0_comparator=tested,has_mraw_comparator=tested,
             evidence_metrics=dict(run_id='D01',aggregate=v,reason=reason,prior=h['prior'],model=h['model'],proposal=h['sha']))
        if node['release_gate']['promotion_permitted']: raise ValueError('unexpected release')
    return dict(trajectory=trail,board=state['working_hypotheses'],graph=graph.to_dict(),
                meaning='Retrospective deterministic reconciliation. No clinical validation. Confidence defaults are not probabilities.')
if __name__=='__main__':
    folder=Path(sys.argv[1])
    report=close(folder)
    print(len(report['trajectory']),len(report['board']),report['graph']['n_claim_nodes'])
    (folder/'reconciliation_v2.json').open('x').write(json.dumps(report,indent=2))
