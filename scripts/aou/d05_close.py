"""Outcome-free proposal audit plus fixed D05 aggregate checks. No model calls."""
import hashlib,json,sys
from pathlib import Path
from codas.core.claim_graph import ScientificClaimGraph
from codas.core.d05_loop import run
def audit(root):
    def sha(f): return hashlib.sha256(f.read_bytes()).hexdigest()
    if sha(root/'report.json')!='a01ec4bbae9668a91443f25f8c03062cfeb7e3407aef292456ee9e2008d17d56' or sha(root/'codas_d05.py')!='1f5edd40394b1be4fc48c4ff63d93df60b451dfedfe88aab89d9f7b8cd96e423':
        raise ValueError('D05 receipt')
    files=sorted((root/'model').glob('*.json'))
    if sorted(f.stem for f in files)!=['P'+str(i) for i in range(6)]+['R00','R01','R10','R11']:
        raise ValueError('missing receipt')
    if sha(root/'tournament.json')!='017ce4aef3653dd13f217a718aa4ec8550415518596e0e8d83bd9787ab820bc2':
        raise ValueError('frozen proposals')
    z=json.loads((root/'tournament.json').read_text())
    if z['hashes']!={p.name:sha(p) for p in files}: raise ValueError('model receipt')
    run(root/'model')
    if z['winner'] is not None: raise ValueError('expected abstention')
    duration=sum(r['end']-r['start'] for r in (json.loads(p.read_text()) for p in files))
    r=json.loads((root/'report.json').read_text())
    a=r['dev']['activity']
    if r['internal'] is not None or r['dev']['passed'] or not (0<a['gain'][1]<a['gain'][0]<.0005<a['gain'][2]):
        raise ValueError('scope')
    graph=ScientificClaimGraph(code_commit='df254df')
    for k in [*z['proposals'],'R']:
        ref=k=='R'
        metrics=dict(run_id='D05',receipt=sha(root/'report.json'),reason='gain_below_margin',aggregate=r) if ref else dict(
            run_id='D05',receipt=z['hashes'][k+'.json'],reason='unscored_abstention',proposal=z['proposals'][k])
        f='overnight_centered_quiet_median' if ref else '_'.join(z['proposals'][k][i] for i in ['stat','scale','transform'])
        node=graph.add_claim_node(node_id='D05_'+k,scientific_question='Can pulse predict low recorded activity?',
          origin='human_directed' if ref else 'human_ai_codesigned',competing_explanations=['history','ascertainment'],
          observable_predictions=['incremental Brier gain'],required_resolution='aligned_minute_steps_and_hr',
          actual_input_resolution='aligned_minute_steps_and_hr',requested_claim_scope='observed_steps_pulse_distribution_proxy',
          feature_name='D05_'+k,feature_formula=f,cohort_and_time_contract=dict(outcome='recorded_steps_06_22',share='A',protocol='ef8414f'),
          test_family_id='D05_R_L',falsification_protocol=['gain','lag','stable','strict','unavailable'],
          falsification_passed=False if ref else None,has_m0_comparator=ref,has_mraw_comparator=False,evidence_metrics=metrics)
        if node['release_gate']['promotion_permitted']: raise ValueError('release')
    return dict(model_seconds=round(duration,2),calls=len(files),graph=graph.to_dict(),model_winner=None,
        clinical=False,internal=False,meaning='Retrospective graph. Only R had forecasts. Insufficient gain, not evidence of absence.')
if __name__=='__main__':
    root=Path(sys.argv[1])
    result=audit(root)
    print(result['model_seconds'],result['graph']['n_claim_nodes'])
    (root/'graph.json').open('x').write(json.dumps(result,indent=2))
