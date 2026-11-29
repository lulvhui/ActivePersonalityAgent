"""Check real counterfactual requests/responses against saved ablation statuses; no API or labels."""
from copy import deepcopy
from pathlib import Path
import sys
ROOT=Path.cwd()
sys.path.insert(0,str(ROOT))
from amp.common import read_json,write_json,digest,parse_json
from amp.curation import trait_citations
from amp.perception import memory_view
from amp.state import normalize_final
RUN=ROOT/'runs/final_validity_check_20261129'


def audit():
    originals={t['sample_id']:t for t in read_json(RUN/'trajectories.json')}
    items={t['sample_id']:t for t in read_json(RUN/'final/final_candidates.json')}
    saved={a['sample_id']:a for a in read_json(RUN/'ablations.json')}
    expected=[]
    for choice in read_json(RUN/'final/final_reviews.json'):
        sid=choice['sample_id'];item=items[sid];candidate=item['candidates'][choice['chosen']]
        for trait,refs in trait_citations(candidate).items():
            level=candidate['final'][trait]['level']
            if level is None or not refs:continue
            memory=deepcopy(item['memory'])
            memory['observations']=[r for r in memory['observations'] if r['id'] not in refs]
            expected.append(dict(sample_id=sid,trait=trait,level_before=level,removed=refs,
                memory_view_fingerprint=digest(memory_view(memory,originals[sid]['observations']))))
    calls=read_json(RUN/'curate-ablate/api_calls.json')
    requests=[read_json(p) for p in sorted((RUN/'curate-ablate/request_inputs').glob('*.json'))]
    responses={}
    for p in (RUN/'curate-ablate/generations').glob('*.json'):
        obj=read_json(p)
        if 'decision' in obj:responses[obj['decision']['response_id']]=obj['decision']
    assert len(requests)==len(calls),(len(requests),len(calls))
    groups=[]
    for request,call in zip(requests,calls):
        content=request['messages'][-1]['content']
        retry=any(part.get('type')=='text' and part.get('text','').startswith('Retry the original task.') for part in content)
        if not retry:groups.append([])
        assert groups,'Correction without initial request'
        groups[-1].append((request,call))
    assert len(groups)==len(expected),(len(groups),len(expected))
    results=[]
    findings=[]
    for group,exp in zip(groups,expected):
        assert all(request['memory_view_sha256']==exp['memory_view_fingerprint'] for request,call in group),exp
        attempts=[]
        for request,call in group:
            decision=responses.get(call.get('response_id'))
            valid=False;error=None;final=None
            try:
                if decision is None:raise ValueError('Missing response / API error')
                if decision.get('finish_reason')!='stop':raise ValueError('Incomplete response: '+str(decision.get('finish_reason')))
                final=normalize_final(parse_json(decision['text']))
                valid=True
            except ValueError as e:error=str(e)
            attempts.append(dict(response_id=call.get('response_id'),valid=valid,error=error))
        actual=saved[exp['sample_id']]['traits'][exp['trait']]
        available=attempts[-1]['valid']
        after=final[exp['trait']]['level'] if available else exp['level_before']
        recomputed='changed' if after!=exp['level_before'] else 'unchanged'
        assert actual['status']==recomputed and actual['level_after']==after,(exp,actual,recomputed,after)
        results.append(dict(exp,attempts=attempts,final_generation_available=available,
            counterfactual_input_matches=True,recorded_status=actual['status'],recomputed_status=recomputed,level_after=after))
        if not available:
            findings.append(dict(command='curate-ablate',sample_id=exp['sample_id'],trait=exp['trait'],
                issue='Unavailable counterfactual Final is reported as unchanged with the original level, rather than an explicit generation failure.',
                location='amp/curation.py:ablate_final',response_ids=[a['response_id'] for a in attempts],
                reproduction='Replay the preserved responses for this request with the original agent.final_stage and ablate_final; no amp edits applied.'))
    result=dict(fingerprint_note='memory_view_sha256 in the raw request logs is amp.common.digest: SHA256 of sorted-key JSON truncated to 24 hex characters. Archive/file SHA256 indexes use the full 64 hex characters.',invocations=len(groups),api_attempts=len(calls),all_counterfactual_inputs_match=True,
        unavailable_finals=sum(not r['final_generation_available'] for r in results),results=results,code_findings=findings)
    write_json(RUN/'published/ablation_audit.json',result)
    return result

if __name__=='__main__':
    result=audit()
    print({k:v for k,v in result.items() if k not in ('results','code_findings')})
