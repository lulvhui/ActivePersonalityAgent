#!/usr/bin/env python3
"""Label-blind, Final-only experiment. Run from repository root with PYTHONPATH=."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tarfile
from datetime import datetime, timezone
from amp import agent as agent_module, perception, state
from amp.agent import ActiveAgent
from amp.backend import QwenAPIBackend
from amp.common import TRAITS, digest
from amp.curation import resample_final

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[2]
THREE = ['low', 'medium', 'high']

def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n')

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def member(tf, suffix):
    names = [m for m in tf.getmembers() if m.name.endswith('/'+suffix)]
    if len(names) != 1:
        raise ValueError(f'Ambiguous archive member: {suffix}')
    return json.load(tf.extractfile(names[0]))

def freeze():
    selected, inventory = [], []
    for group, people in [('teacher_seed_c56ec92_20261127', [106,167,183]),
                          ('teacher_pilot5_grounded_20261127', [138,176,193])]:
        for person in people:
            choices = []
            for path in sorted((ROOT/'runs'/group/'published/archives').glob(f'IELTS_{person}*.tar*')):
                if not (path.name.startswith(f'IELTS_{person}.') or path.name.startswith(f'IELTS_{person}_r')):
                    continue
                with tarfile.open(path) as tf:
                    summary, ts, cfg = (member(tf, x) for x in ['summary.json','trajectories.json','config.json'])
                for t in ts:
                    assert t['sample_id'] == f'IELTS:{person}' and t['split'] == 'train' and not t['offline']
                    complete = summary['status'] == 'complete' and t['run_status'] == 'complete'
                    choices.append((complete, path.name, path, t, cfg, summary))
            complete, _, path, t, cfg, summary = max(choices, key=lambda x: (x[0],x[1]))
            # Only these inputs can reach resample_final; old Final and labels are discarded.
            frozen = {key: deepcopy(t[key]) for key in ['sample_id','memory','observations','pool','stop_reason','steps','score']}
            selected.append((frozen,cfg))
            inventory.append(dict(sample_id=t['sample_id'],archive=str(path.relative_to(ROOT)),archive_sha256=sha(path),
                                  run_status=t['run_status'],summary_status=summary['status'],complete=complete,
                                  memory_amp_digest=digest(t['memory']),final_inputs_amp_digest=digest(frozen),
                                  memory_records=len(t['memory'].get('observations',[]))))
    return selected, inventory

class FinalBackend(QwenAPIBackend):
    """One actual request per slot; no retries, media, or non-Final generation."""
    def generate(self, messages, kind, step, parse=True):
        assert kind == 'final'
        if self.slot_sent:
            raise ValueError('Preregistered budget: no extra API format-repair call')
        for msg in messages:
            if isinstance(msg.get('content'),list):
                assert all(p['type']=='text' for p in msg['content'])
        self.slot_sent = True
        return super().generate(messages,kind,step,parse)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--credential-file',type=Path)
    args=parser.parse_args()
    selected, inventory = freeze()
    prereg = OUT/'preregistration.txt'
    if not prereg.exists():
        prereg.write_bytes((OUT/'README.txt').read_bytes())
    manifest=dict(base_commit='74d5f2cf3745baea298a62faea71bae2b352f9ba',
                  preregistration_sha256=sha(prereg),inputs=inventory,
                  config= {k:v for k,v in selected[0][1].items() if k!='generation_log_dir'},
                  model='qwen3.8-omni-flash',max_tokens=8192,reasoning_effort='medium',planned_api_calls=24)
    old_manifest=OUT/'input_manifest.json'
    if old_manifest.exists():
        assert json.loads(old_manifest.read_text()) == manifest, 'Frozen inputs or config changed'
    else: dump(old_manifest,manifest)
    print(json.dumps(dict(inputs=inventory,prepared=True),ensure_ascii=False),flush=True)
    if args.prepare_only:return
    if args.credential_file:
        # Read only the single explicitly supplied path; never log values.
        for line in args.credential_file.read_text().splitlines():
            key,sep,value=line.strip().removeprefix('export ').partition('=')
            if sep and key=='DASHSCOPE_API_KEY':os.environ[key]=value.strip().strip('\"\'')
    if not os.environ.get('DASHSCOPE_API_KEY'):
        raise SystemExit('DASHSCOPE_API_KEY is required; no calls made')
    results_path=OUT/'final_calls.json'
    if results_path.exists():
        raise SystemExit('Existing results: refusing automatic resume or duplicate calls')
    backend=FinalBackend('https://dashscope.aliyuncs.com/compatible-mode/v1',model=manifest['model'],
                         max_tokens=8192,reasoning_effort='medium',allow_external=True)
    cfg=deepcopy(selected[0][1])
    agent=ActiveAgent(backend,None,None,cfg)
    original=[m.LEVELS for m in (agent_module,perception,state)]
    calls=[]
    try:
        for t,_ in selected:
            before=digest(t)
            for k in (1,2):
                for arm in ('A','B'):
                    for module,levels in zip((agent_module,perception,state),original):
                        module.LEVELS=levels if arm=='A' else THREE
                    backend.slot_sent=False
                    started=datetime.now(timezone.utc).isoformat()
                    call=dict(sample_id=t['sample_id'],arm=arm,k=k,started_at=started)
                    try:
                        item=resample_final(agent,t,t['memory'],1)['candidates'][0]
                        call.update(final_status=item['final_status'],final_error=item['final_error'],
                                    traits=[dict(trait=trait,level=item['final'][trait]['level'],
                                                 reasoning_summary=str(item['final'][trait].get('reasoning') or item['final_explanation'] or '')[:400]) for trait in TRAITS])
                        call['usage']={key:item['decision'].get(key) for key in ['prompt_tokens','completion_tokens','finish_reason','model']}
                    except RuntimeError:
                        call.update(final_status='api_error',final_error='API request failed; no retry',
                                    traits=[dict(trait=trait,level=None,reasoning_summary='') for trait in TRAITS])
                    call['actual_api_call']=backend.slot_sent
                    calls.append(call)
                    dump(results_path,calls)
                    (OUT/'final_predictions.jsonl').write_text(''.join(json.dumps(dict(sample_id=c['sample_id'],arm=c['arm'],k=c['k'],**item),ensure_ascii=False)+'\n' for c in calls for item in c['traits']))
                    assert digest(t)==before, 'Frozen input mutated'
                    print(f"{len(calls)}/24 {t['sample_id']} {arm} k={k}: {call['final_status']}",flush=True)
    finally:
        for module,levels in zip((agent_module,perception,state),original):module.LEVELS=levels
    assert len(calls)==24 and len(backend.calls)==24
    dump(OUT/'execution.json',dict(api_calls=len(backend.calls),jev_calls=0,observation_calls=0,
                                  completed_at=datetime.now(timezone.utc).isoformat(),
                                  calls=[{key:c.get(key) for key in ['kind','status','http_status','elapsed_seconds']} for c in backend.calls]))

if __name__=='__main__':main()
