"""Persist negative evidence and a private, itemized cost record. No BigQuery operations."""
import json
import hashlib
import os
import csv
from pathlib import Path
from codas.core.claim_graph import ScientificClaimGraph
from codas.aou.scientific_memory import research_brief
from .v104_live import ROOT, LIMIT, TIB, write
from .v104_measure import digest
from .v104_summary import load

def graph_for_run(daily,q,score,manifest):
    g=ScientificClaimGraph(code_commit='30fc124')
    if score['promotion'] is not False or daily['tournament_decision']['passes_prespecified_confirmation_recommendation_gate']:
        raise ValueError("Unexpected promotion. Requires review.")
    if daily['tournament_decision']['development_verdict']!='STOP_FAVOR_CLINICAL_M0':
        raise ValueError("Different study")
    for key,scope,formula in [('M2','activity_adjusted_zone_minutes_proxy','zone_minutes - expected_zone'),
                             ('H1','cadence_matched_hr_response','late_walk_cost - early_walk_cost'),
                             ('H2','rmst_active_spell_duration','early_rmst_10 - late_rmst_10')]:
        is_daily=key=='M2'
        resolution='daily_summaries' if is_daily else 'aligned_minute_steps_and_hr'
        if is_daily:
            evidence=dict(reason=daily['tournament_decision']['development_verdict'],
                          contrasts=daily['paired_contrasts'],resolution='daily proxy')
        else:
            if q[key]['passed'] or 'RELIABILITY_OR_SUPPORT' not in score[key]['blocked_by']:
                raise ValueError("Unexpected measurement gate. Requires review.")
            evidence=dict(reason=score[key]['blocked_by'],reliability=q[key],
                          primary=score[key]['primary'],holm=score[key]['holm'],
                          predictions=score[key].get('perf'),sensitivities=score[key].get('checks'))
        evidence['manifest_sha256']=manifest
        # An unsupported measurement is not evidence against the underlying biology.
        node=g.add_claim_node(node_id='V104a_'+key,
            scientific_question='Does the marker improve 180-day HbA1c prediction beyond clinical history and raw summaries?',
            origin='human_ai_codesigned',competing_explanations=['sensor coverage','clinical history'],
            observable_predictions=['incremental out-of-fold prediction with acceptable calibration'],
            required_resolution=resolution,actual_input_resolution=resolution,
            requested_claim_scope=scope,feature_name=key,feature_formula=formula,
            cohort_and_time_contract=dict(split='A',salt=0,horizon=180,tolerance=30,first_eligible=True),
            test_family_id='F3_v10_3_primary_prospective_hba1c' if is_daily else 'FAM_PRIMARY_H1_H2_HOLM2',
            falsification_protocol=['prediction vs M0 and Mraw'] if is_daily else ['repeatability','support','incremental prediction'],
            falsification_passed=None,has_m0_comparator=is_daily or 'perf' in score[key],
            has_mraw_comparator=is_daily or 'perf' in score[key],evidence_metrics=evidence)
        if node['release_gate']['promotion_permitted']:
            raise RuntimeError("Invalid release")
    return g.to_dict()

def main():
    os.umask(0o077)
    costs=load('costs')
    if sum(r['cap'] for r in costs.values())>LIMIT or any(not 0<=r['billed']<=r['cap'] for r in costs.values()):
        raise ValueError('cost check')
    artifacts=['panel_ok.json','v7_hba1c.timeline.csv','minutes_ok.json','signals.npy','keys.npz',
        'costs.json','quality.json','features.csv','score.json','daily.json','posthoc_measurement.json','posthoc_robustness.json']
    manifest={f:digest(ROOT/f) for f in artifacts}
    for name in ['live','minutes','panel','measure','score','diagnostics','robustness','summary']:
        script='v104_'+name+'.py'
        actual=digest(ROOT.parent/script)
        if actual!=digest(Path(__file__).with_name(script)):
            raise RuntimeError('script mismatch '+name)
        manifest[script]=actual
    for stage,r in costs.items():
        sql=stage+'_'+r['sql'][:10]+'.sql'
        if digest(ROOT/sql)!=r['sql']:
            raise ValueError("SQL mismatch")
        manifest[sql]=r['sql']
    q=load('quality')
    score=load('score')
    if not (score['clinical']==manifest['v7_hba1c.timeline.csv']==load('panel_ok')['sha'] and
            q['sha']==score['features']==manifest['features.csv'] and
            manifest['signals.npy']==load('minutes_ok')['sha'] and manifest['keys.npz']==load('minutes_ok')['key_sha'] and
            score['script']==manifest['v104_score.py'] and q['script']==manifest['v104_measure.py']):
        raise RuntimeError('lineage broken')
    write(ROOT/'verified_manifest.json',manifest)
    g=graph_for_run(load('daily'),q,score,digest(ROOT/'verified_manifest.json'))
    write(ROOT/'discovery_claims.json',g)
    write(ROOT/'research_memory.json',dict(brief=research_brief('hba1c'),records=g['negative_result_memory']))
    with (ROOT/'query_costs.csv').open('w') as fp:
        out=csv.writer(fp)
        out.writerow(['stage','job_id','estimated_bytes','maximum_bytes','billed_bytes','standard_rate_USD','cache'])
        for k,v in costs.items():
            out.writerow([k,v['job'],v['estimate'],v['cap'],v['billed'],v['billed']*6.25/TIB,v['cache']])
    print('VERIFIED',len(manifest),'sources',len(costs),'jobs',len(g['negative_result_memory']),'negative entries')
    print('release',[(n['node_id'],n['release_gate']['promotion_permitted']) for n in g['nodes']])
if __name__=='__main__':
    main()
