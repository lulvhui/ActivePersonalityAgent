"""Record full SHA256 hashes before inspecting any offline labels."""
from datetime import datetime,timezone
import hashlib
from pathlib import Path
import sys
ROOT=Path.cwd()
sys.path.insert(0,str(ROOT))
from amp.common import read_json,write_json
RUN=ROOT/'runs/final_validity_check_20261129'
PUB=RUN/'published'
assert not (PUB/'label_blind_freeze.json').exists(),'Refuse to overwrite the pre-label freeze'
assert read_json(RUN/'curate-ablate_exit.json')['returncode']==0
assert len(read_json(RUN/'ablations.json'))==6
choices=read_json(RUN/'final/final_reviews.json')
assert all(c['reviewer']=='auto_validation_only' and all(v is None for v in c['traits'].values()) for c in choices)
paths=['trajectories.json','reviews.json','final/final_candidates.json','final/final_reviews.json','ablations.json',
       'published/automatic_trait_results.json','published/final_reviews.json']
write_json(PUB/'label_blind_freeze.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),
    phase='After all automatic checks, before offline label inspection',
    sha256={p:hashlib.sha256((RUN/p).read_bytes()).hexdigest() for p in paths},
    chosen_rule='Max stability-passed trait count; tie smallest index',human_trait_verdicts_all_blank=True))
print('Frozen before labels:',len(paths),'files')
