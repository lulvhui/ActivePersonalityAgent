"""B: actual CLI resampling, automatic choice, actual CLI ablation. Never export SFT."""
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path.cwd()
sys.path.insert(0,str(ROOT))
from amp import curation
from amp.common import read_json,write_json
RUN=ROOT/'runs/final_validity_check_20261129'
PUB=RUN/'published'


def run(command,output,extra):
    cmd=[sys.executable,str(PUB/'scripts/cli_logged.py'),'--config',str(PUB/'config.json'),command,
         '--trajectories',str(RUN/'trajectories.json'),'--reviews',str(RUN/'reviews.json'),
         '--output',str(output),'--api','--allow-external',*extra]
    env=dict(os.environ,VALIDATION_LOG_DIR=str(RUN/command))
    # Base URL is loaded in cli_logged.py; explicitly forward its non-secret value.
    sys.path.insert(0,str(ROOT/'runs/perception_acquisition_20261129/published/scripts'))
    from acquire import load_credentials
    load_credentials()
    cmd+=['--base-url',os.environ['DASHSCOPE_BASE_URL']]
    with (RUN/f'{command}.log').open('w') as log:
        p=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
    write_json(RUN/f'{command}_exit.json',dict(command=cmd,returncode=p.returncode))
    if p.returncode:raise SystemExit(p.returncode)


if __name__=='__main__':
    run('curate-final',RUN/'final',['--k','4'])
    items=read_json(RUN/'final/final_candidates.json')
    choices=read_json(RUN/'final/final_reviews.json')
    # Preserve the genuine blank human template as well as the automatic choice.
    write_json(RUN/'final/final_reviews.blank.json',choices)
    for item,choice in zip(items,choices):
        scores=[sum(curation.stability(item,i).values()) for i in range(len(item['candidates']))]
        chosen=max(range(len(scores)),key=lambda i:(scores[i],-i))
        choice.update(chosen=chosen,reviewer='auto_validation_only',
            reason='Automatic max stability-count, tie smallest index. NOT HUMAN REVIEW; SFT EXPORT PROHIBITED.',
            selection_scores=scores)
        assert all(v is None for v in choice['traits'].values())
    write_json(RUN/'final/final_reviews.json',choices)
    print('Automatic chosen:',[(c['sample_id'],c['chosen'],c['selection_scores']) for c in choices],flush=True)
    run('curate-ablate',RUN/'ablations.json',['--final-candidates',str(RUN/'final/final_candidates.json'),
        '--final-reviews',str(RUN/'final/final_reviews.json')])
