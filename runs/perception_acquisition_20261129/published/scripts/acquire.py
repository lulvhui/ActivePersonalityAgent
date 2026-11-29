"""Label-blind single-rollout acquisition. Run from checkout root with active-personality Python."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import random
import shlex
import subprocess
import sys

ROOT = Path.cwd()
MAIN = Path('/mnt/r6_hdd4t/lhlu/ActivePersonalityAgent')
RUN = ROOT/'runs/perception_acquisition_20261129'
PUB = RUN/'published'
sys.path.insert(0, str(ROOT))
from amp.common import read_json, read_jsonl, write_json, write_jsonl
from scripts.test_api_teacher import diagnostic_row


def load_credentials():
    os.environ['PATH'] = str(Path(sys.executable).parent) + os.pathsep + os.environ['PATH']
    # Read in place, never copy the credential file or log its values.
    for line in (MAIN/'.env').read_text().splitlines():
        line = line.strip().removeprefix('export ')
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, value = line.split('=', 1)
        if key in ('DASHSCOPE_API_KEY', 'DASHSCOPE_BASE_URL'):
            os.environ.setdefault(key, shlex.split(value)[0] if value else '')


def prepare():
    manifest = MAIN/'runs/data/train.jsonl'
    # Discard labels immediately; selection only sees IDs, split and raw input fields.
    rows = [diagnostic_row(r) for r in read_jsonl(manifest)]
    excluded = {'106','138','167','176','183','193'}
    heldout = {str(r['person_id']) for split in ('dev','test')
               for r in read_jsonl(MAIN/f'runs/data/{split}.jsonl') if r['dataset']=='IELTS'}
    eligible = sorted([r for r in rows if r['dataset']=='IELTS' and r['split']=='train'
                       and str(r['person_id']) not in excluded | heldout], key=lambda r:int(r['person_id']))
    assert len({r['person_id'] for r in eligible}) == len(eligible)
    chosen = random.Random(20261129).sample(eligible, 10)
    assert all(Path(r['video']).is_file() for r in chosen)
    config = read_json(ROOT/'runs/teacher_seed_c56ec92_20261127/published/config.json')
    config.update(data_root=str(MAIN/'data/TraitEvidenceGraphAgent'), model=str(MAIN/'models/Qwen2.5-Omni-3B'),
                  cache=str(MAIN/'cache/media'), jev_cache=str(MAIN/'cache/jev'),
                  max_steps=64, max_new_tokens=8192, coarse_chunk_seconds=60, scorer='offline')
    write_json(PUB/'config.json', config)
    write_jsonl(PUB/'manifest.jsonl', chosen)
    write_json(PUB/'plan.json', dict(source_commit='0665451598f8659fac11546861da45732cd7cf7f',
        source_manifest=str(manifest), source_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        sample_ids=[r['id'] for r in chosen], seed=20261129, excluded_persons=sorted(excluded,key=int),
        eligible_persons=[r['person_id'] for r in eligible],
        selection='Discard labels; filter IELTS Train, exclude six used persons and all IELTS Dev/Test IDs; sort eligible persons numerically; random.Random(20261129).sample(eligible,10), without replacement. One part1 full-video task per person, matching the prior experiment task unit.',
        dev_test_overlap=sorted({r['person_id'] for r in chosen}&heldout),
        rollouts_per_person=1, parallel_rollouts=3, model='qwen3.8-omni-flash', max_steps=64,
        max_new_tokens=8192, reasoning_effort='medium', coarse_chunk_seconds=60, scorer='offline',
        jev_api_calls=0, labels_in_teacher_input=False, retries='Existing agent format-validation attempts only; API backend has no automatic HTTP retry. No rollout repair or rerun.',
        judge_model=str(MAIN/'models/Qwen2.5-Omni-7B'), student_model=config['model'], sample_rate=.2,
        prescreen_seed=config['seed'], human_review_complete=False, sft_export_authorized=False))
    (PUB/'source_diff.patch').write_bytes(subprocess.check_output(['git','diff','4cdc434','HEAD','--','amp']))
    return chosen


def acquire(row):
    name = row['id'].replace(':','_')
    out = RUN/'raw'/name
    out.mkdir(parents=True,exist_ok=True)
    cmd = [sys.executable,'scripts/test_api_teacher.py','--manifest',str(PUB/'manifest.jsonl'),
        '--sample-id',row['id'],'--config',str(PUB/'config.json'),'--output',str(out),
        '--reasoning-effort','medium','--max-new-tokens','8192','--max-steps','64','--allow-external']
    with (out/'process.log').open('w') as log:
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    summary = read_json(out/'summary.json') if (out/'summary.json').exists() else {'status':'launcher_failed'}
    print(row['id'],summary.get('status'),summary.get('api_calls'),flush=True)
    return dict(summary, sample_id=row['id'],returncode=result.returncode)


if __name__=='__main__':
    load_credentials()
    selected = prepare()
    print('Selected', [r['id'] for r in selected],flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(acquire,selected))
    write_json(PUB/'batch_status.json',results)
    trajectories = [t for r in selected for t in read_json(RUN/'raw'/r['id'].replace(':','_')/'trajectories.json')]
    write_json(RUN/'all_trajectories.json',trajectories)
    write_json(RUN/'complete_trajectories.json',[t for t in trajectories if t.get('run_status')=='complete'])
