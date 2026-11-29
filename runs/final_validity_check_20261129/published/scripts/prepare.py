"""Freeze the requested prior complete trajectories; no labels are read."""
import hashlib
import json
from pathlib import Path
import sys
import tarfile
ROOT=Path.cwd()
sys.path.insert(0,str(ROOT))
from amp.common import digest, read_json, write_json
from amp import curation
from amp.perception import memory_view
RUN=ROOT/'runs/final_validity_check_20261129'
PUB=RUN/'published'


def trajectory_from(archive):
    with tarfile.open(archive) as tar:
        member=next(m for m in tar.getmembers() if m.name.endswith('/trajectories.json'))
        return json.load(tar.extractfile(member))


def verified_archive_hash(archive):
    index=read_json(archive.parent.parent/'index.json')
    entries=index.get('original_runs',index.get('packages',[]))
    expected=next(item['sha256'] for item in entries if item['path']=='archives/'+archive.name)
    actual=hashlib.sha256(archive.read_bytes()).hexdigest()
    assert actual==expected,archive
    return actual


def latest_final_timestamp(archive):
    with tarfile.open(archive) as tar:
        return max((int(m.name.rsplit('_',1)[-1].removesuffix('.json')) for m in tar.getmembers() if '/generations/final_' in m.name),default=0)


def prepare():
    trajectories=[]
    provenance=[]
    for pid in ('106','167','183','138','176','193'):
        group='teacher_seed_c56ec92_20261127' if pid in ('106','167','183') else 'teacher_pilot5_grounded_20261127'
        archives=sorted((ROOT/f'runs/{group}/published/archives').glob(f'IELTS_{pid}*.tar.xz'))
        candidates=[]
        for archive in archives:
            for t in trajectory_from(archive):
                if t.get('run_status')=='complete':
                    candidates.append((archive,t))
        # Choose by actual saved Final response time; r2 is latest for all three requested seed persons.
        archive,t=max(candidates,key=lambda pair:latest_final_timestamp(pair[0]))
        assert t['split']=='train' and not t.get('offline')
        trajectories.append(t)
        provenance.append(dict(sample_id=t['sample_id'],archive=str(archive.relative_to(ROOT)),
            archive_sha256=verified_archive_hash(archive),archive_verified_against_published_index=True,memory_fingerprint=digest(t['memory']),
            final_generation_timestamp_ns=latest_final_timestamp(archive),
            selection='Latest complete by saved Final response timestamp' if pid in ('106','167','183') else 'Grounded complete rollout'))
    reviews,_=curation.prescreen(trajectories)
    for r in reviews:
        r.update(action='keep',reviewer='auto_validation_only',reason='Automatic all-keep solely for validation; NOT HUMAN REVIEW; MUST NOT EXPORT SFT')
    frozen_checks=[]
    for t in trajectories:
        memory,_,dropped=curation.reviewed_memory(t,reviews)
        def findings(m):return [{k:v for k,v in record.items() if k!='semantic_review'} for record in m['observations']]
        assert findings(memory)==findings(t['memory'])
        original_view=memory_view(t['memory'],t['observations'])
        assert original_view==memory_view(memory,t['observations'])
        frozen_checks.append(dict(sample_id=t['sample_id'],original_memory_fingerprint=digest(t['memory']),
            reviewed_memory_fingerprint=digest(memory),content_unchanged=True,dropped=dropped,records=len(memory['observations']),
            final_memory_view_unchanged=True,final_memory_view_fingerprint=digest(original_view)))
    write_json(PUB/'frozen_memory_check.json',frozen_checks)
    write_json(RUN/'trajectories.json',trajectories)
    write_json(RUN/'reviews.json',reviews)
    write_json(PUB/'provenance.json',provenance)
    write_json(PUB/'plan.json',dict(source_commit='0665451598f8659fac11546861da45732cd7cf7f',
        sample_ids=[t['sample_id'] for t in trajectories],k=4,model='qwen3.8-omni-flash',reasoning_effort='medium',
        max_new_tokens=8192, memory_frozen=True,
        memory_note='No finding edits/drops; reviewed_memory adds semantic_review metadata via existing curation code. Original frozen memory and resampled-memory fingerprints both retained.',
        human_pair_policy=dict(groups='both automatic-pass, both not-pass, mixed; additionally any-pass-endpoint vs any-not-pass-endpoint, with mixed pairs in both groups once',ties='Exact direction agreement; predicted ties match only human ties; decisive coverage and agreement reported separately',sources='Each CSV separately; combined canonical pair/trait union excludes conflicting human directions without adjudicating them'),
        human_review=False,reviewer='auto_validation_only',sft_export_prohibited=True,labels_in_generation_or_selection=False,
        chosen_rule='Maximize sum(curation.stability(item,index).values()); tie: smallest index. No trait judgments filled.',
        offline_diagnostic='Only after chosen and ablation are saved: Train-fitted raw-score tertiles with linear quantiles; map five predicted ordinal levels via Train quintile centers from prior label_bins, then apply tertile edges. Also report fixed [0,0,1,2,2] mapping as sensitivity. Null excluded from accuracy denominator and coverage reported. Human pairs only with both endpoints in six persons; ties reported separately.'))
    config=read_json(ROOT/'runs/perception_acquisition_20261129/published/config.json')
    write_json(PUB/'config.json',config)
    print('Frozen:',[(x['sample_id'],Path(x['archive']).name) for x in provenance])
    assert curation.check_reviews(trajectories,reviews)==([],[])

if __name__=='__main__':prepare()
