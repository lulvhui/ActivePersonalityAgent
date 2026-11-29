"""Label-blind check statistics. Offline label diagnostic is a separate later script."""
from collections import Counter
from pathlib import Path
import math
import json
import shutil
import sys
ROOT=Path.cwd()
sys.path.insert(0,str(ROOT))
from amp import curation
from amp.perception import memory_view
from amp.common import TRAITS,LEVELS,digest,read_json,write_json
RUN=ROOT/'runs/final_validity_check_20261129'
PUB=RUN/'published'


def rate(n,d):return dict(n=n,denominator=d,rate=n/d if d else None)


def counts(levels):return dict(Counter('null' if x is None else str(x) for x in levels))


def main():
    candidates=read_json(RUN/'final/final_candidates.json')
    choices=read_json(RUN/'final/final_reviews.json')
    ablations=read_json(RUN/'ablations.json')
    byid={x['sample_id']:x for x in candidates}
    abid={x['sample_id']:x for x in ablations}
    original={t['sample_id']:t for t in read_json(RUN/'trajectories.json')}
    assert all(c['reviewer']=='auto_validation_only' and all(v is None for v in c['traits'].values()) for c in choices)
    rows=[]
    request_memory_checks=[]
    for item in candidates:
        expected=memory_view(original[item['sample_id']]['memory'],original[item['sample_id']]['observations'])
        for c in item['candidates']:
            payloads=[]
            for message in c['decision'].get('messages',[]):
                content=message.get('content')
                if not isinstance(content,list):continue
                for part in content:
                    if part.get('type')!='text':continue
                    try:payload=json.loads(part['text'])
                    except (ValueError,TypeError):continue
                    if isinstance(payload,dict) and 'memory' in payload:payloads.append(payload)
            assert len(payloads)==1 and payloads[0]['memory']==expected,(item['sample_id'],c['index'])
            assert not any(key in payloads[0] for key in ('labels','labels_raw','scoring_feedback'))
            request_memory_checks.append(dict(sample_id=item['sample_id'],index=c['index'],memory_view_fingerprint=digest(expected),matches_frozen_memory=True))
    gate_checks=[]
    for choice in choices:
        sid=choice['sample_id'];item=byid[sid];index=choice['chosen'];cand=item['candidates'][index]
        stable=curation.stability(item,index)
        before=original[sid]['memory']
        after=item['memory']
        # Existing reviewed_memory adds semantic_review metadata, without changing source findings.
        def content(m):return [{k:v for k,v in r.items() if k!='semantic_review'} for r in m['observations']]
        assert content(before)==content(after)
        assert memory_view(before,original[sid]['observations'])==memory_view(after,original[sid]['observations'])
        ab=abid[sid]
        gate_checks.append(dict(sample_id=sid,final_gate=curation.final_gate(item,choice,ab)))
        for trait in TRAITS:
            status=ab['traits'][trait]['status']
            rows.append(dict(sample_id=sid,trait=trait,chosen=index,level=cand['final'][trait]['level'],
                stability=stable[trait],ablation_status=status,ablation_pass=status in ('changed','null'),
                automatic_two_checks_pass=stable[trait] and status in ('changed','null'),
                valid_candidate=cand['final_status']=='generated' and not cand['contextual_errors']))
    pertrait={}
    for t in TRAITS:
        group=[r for r in rows if r['trait']==t]
        levels=[c['final'][t]['level'] for item in candidates for c in item['candidates']]
        distribution=counts(levels)
        maxshare=max(distribution.values())/len(levels)
        pertrait[t]=dict(stability_selected=rate(sum(r['stability'] for r in group),len(group)),
            stability_all_candidates=rate(sum(curation.stability(item,i)[t] for item in candidates for i in range(len(item['candidates']))),len(levels)),
            ablation_status_counts={s:sum(r['ablation_status']==s for r in group) for s in ('changed','unchanged','uncited','null')},
            automatic_two_checks_pass=rate(sum(r['automatic_two_checks_pass'] for r in group),len(group)),
            automatic_two_checks_and_valid_candidate=rate(sum(r['automatic_two_checks_pass'] and r['valid_candidate'] for r in group),len(group)),
            candidate_levels=distribution,chosen_levels=counts(r['level'] for r in group),
            candidate_levels_by_index={str(i):counts(item['candidates'][i]['final'][t]['level'] for item in candidates) for i in range(4)},
            largest_level_share=maxshare,collapse_at_80_percent=maxshare>=.8,
            level_band_counts=dict(very_low_or_low=sum(x in ('very_low','low') for x in levels),medium=sum(x=='medium' for x in levels),high_or_very_high=sum(x in ('high','very_high') for x in levels),null=sum(x is None for x in levels)),
            low_band_share=sum(x in ('very_low','low') for x in levels)/len(levels),
            high_band_share=sum(x in ('high','very_high') for x in levels)/len(levels),
            non_null_distinct_levels=sorted({x for x in levels if x is not None},key=LEVELS.index),
            entropy_bits=-sum((n/len(levels))*math.log2(n/len(levels)) for n in distribution.values()))
    shutil.copy2(RUN/'reviews.json',PUB/'reviews.auto_validation_only.json')
    shutil.copy2(RUN/'final/final_reviews.json',PUB/'final_reviews.json')
    shutil.copy2(RUN/'ablations.json',PUB/'ablations.json')
    (PUB/'final_packet.md').write_text('> AUTOMATIC VALIDATION ONLY — NOT HUMAN REVIEW. DO NOT EXPORT SFT. chosen was selected by the fixed stability rule; all trait support judgments remain blank.\n\n'+(RUN/'final/final_packet.md').read_text(),encoding='utf-8')
    write_json(PUB/'automatic_trait_results.json',rows)
    write_json(PUB/'export_gate_check.json',gate_checks)
    logcounts={stage:len(read_json(RUN/stage/'api_calls.json')) for stage in ('curate-final','curate-ablate')}
    from audit_ablation import audit
    ablation_audit=audit()
    report=dict(source_commit=read_json(PUB/'plan.json')['source_commit'],
        warning='AUTOMATIC VALIDATION ONLY. All-keep reviews are NOT HUMAN REVIEW. Trait support verdicts remain blank. MUST NOT EXPORT SFT.',
        plan=read_json(PUB/'plan.json'),provenance=read_json(PUB/'provenance.json'),
        jev_api_calls=0,training=False,people=len(candidates),candidate_count=sum(len(x['candidates']) for x in candidates),api_calls=logcounts,
        chosen=[dict(sample_id=c['sample_id'],chosen=c['chosen'],stability_counts=c['selection_scores']) for c in choices],
        per_trait=pertrait,overall_two_checks_pass=rate(sum(r['automatic_two_checks_pass'] for r in rows),len(rows)),
        overall_two_checks_and_valid_candidate=rate(sum(r['automatic_two_checks_pass'] and r['valid_candidate'] for r in rows),len(rows)),
        whole_final_automatic_checks_pass=rate(sum(all(r['automatic_two_checks_pass'] for r in rows if r['sample_id']==c['sample_id']) for c in choices),len(choices)),
        predictive_coverage=rate(sum(r['level'] is not None for r in rows),len(rows)),
        candidate_protocol_status=dict(Counter(c['final_status'] for item in candidates for c in item['candidates'])),
        contextual_errors=[dict(sample_id=item['sample_id'],index=c['index'],errors=c['contextual_errors']) for item in candidates for c in item['candidates'] if c['contextual_errors']],
        gate_checks=gate_checks,exported_sft_rows=0,human_review=False,
        final_request_memory_checks=request_memory_checks,
        code_checks=dict(curate_final_cli=read_json(RUN/'curate-final_exit.json'),curate_ablate_cli=read_json(RUN/'curate-ablate_exit.json'),
            curate_export='Not invoked: automatic all-keep is prohibited from becoming perception SFT. Actual candidate Final gates checked directly; missing human trait verdicts must block all Finals.'),
        definitions=dict(level_order=LEVELS,stability='Chosen level, including null, appears in at least half of K=4 candidates.',
            ablation_pass='changed or null, matching final_gate. null is abstention, not an evidence-removal call.',
            automatic_two_checks='stability AND ablation_pass, evaluated trait by trait; human support is not evaluated.',
            collapse='Largest pooled single-level share >= 0.8 (descriptive heuristic fixed before inspecting outcomes). Also report low (very_low,low)/medium/high (high,very_high)/null bands to reveal range restriction, especially N.',
            independence='Four candidates per person are dependent; counts are descriptive, not held-out statistical evidence.'),
        ablation_audit_summary={k:v for k,v in ablation_audit.items() if k not in ('results','code_findings')},
        code_findings=ablation_audit['code_findings'],limitations=['All source Memories lack human perception review; automatic keep is for this validation only.',
            'No human per-trait support review. Passing two automatic checks does not imply evidence validity or SFT eligibility.',
            'Six specified historical Train persons, including regression cases, are not a representative random evaluation set. Traits and repeated candidates are dependent.',
            'Hosted API request does not set temperature; CLI --temperature affects local backend only. Ablation randomness is not strictly controlled by this API adapter.'])
    write_json(PUB/'report.json',report)

if __name__=='__main__':main()
