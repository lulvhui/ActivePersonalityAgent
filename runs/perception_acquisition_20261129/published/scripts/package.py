"""Archive audit artifacts and build SHA256 indexes; exclude credentials/media/weights."""
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import tarfile
ROOT=Path.cwd()
MAIN=Path('/mnt/r6_hdd4t/lhlu/ActivePersonalityAgent')
FORBIDDEN={'.mp4','.avi','.mov','.webm','.wav','.mp3','.flac','.m4a','.safetensors','.ckpt','.pt','.pth'}


def safe(path):
    assert path.suffix not in FORBIDDEN and not path.name.startswith('.env'),path
    assert '__pycache__' not in path.parts,path


def archive(target,sources):
    members=[]
    for source in sources:
        if not source.exists():continue
        paths=sorted(source.rglob('*')) if source.is_dir() else [source]
        for path in paths:
            if path.is_file() and '__pycache__' not in path.parts:
                safe(path)
                members.append(path)
    if not members:return
    with tarfile.open(target,'w:xz') as tar:
        for path in members:
            tar.add(path,arcname=str(path.relative_to(target.parents[2])),recursive=False)


def package(name):
    run=ROOT/'runs'/name
    pub=run/'published'
    (pub/'archives').mkdir(exist_ok=True)
    (pub/'logs').mkdir(exist_ok=True)
    if name.startswith('perception'):
        archive(pub/'archives/raw_rollouts.tar.xz',[run/'raw',run/'preflight_missing_ffmpeg'])
        archive(pub/'archives/trajectories.tar.xz',[run/'all_trajectories.json',run/'complete_trajectories.json'])
        archive(pub/'archives/prescreen.tar.xz',[run/'prescreen',run/'prescreen_local_generations',run/'prescreen_checkpoints',run/'prescreen_runtime.json'])
        logs=['acquisition.log','pipeline.log','prescreen.log','prescreen_cpu_aborted.log','prescreen_exit_code.txt','unit_tests.log']
    else:
        archive(pub/'archives/frozen_inputs.tar.xz',[run/'trajectories.json',run/'reviews.json'])
        archive(pub/'archives/final_validation.tar.xz',[run/'final',run/'ablations.json',run/'curate-final',run/'curate-ablate',run/'curate-final_exit.json',run/'curate-ablate_exit.json'])
        logs=['validation.log','curate-final.log','curate-ablate.log']
        shutil.copy2(ROOT/'runs/perception_acquisition_20261129/unit_tests.log',pub/'logs/unit_tests.log')
    for name in logs:
        if (run/name).exists():shutil.copy2(run/name,pub/'logs'/name)
    for path in pub.rglob('__pycache__'):shutil.rmtree(path)
    # Check every published source file and every archive member for the actual secret.
    keys=[]
    for line in (MAIN/'.env').read_text().splitlines():
        line=line.strip().removeprefix('export ')
        if '=' in line:
            key,value=line.split('=',1)
            if 'KEY' in key and value:
                parsed=shlex.split(value)
                if parsed and len(parsed[0])>=8:keys.append(parsed[0].encode())
    entries=[]
    for path in sorted(pub.rglob('*')):
        if not path.is_file() or path.name in ('index.json','SHA256SUMS'):continue
        safe(path)
        data=path.read_bytes()
        assert not any(k in data for k in keys),'Credential leak detected (value withheld)'
        entry=dict(path=str(path.relative_to(pub)),bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
        if path.name.endswith('.tar.xz'):
            files=[]
            with tarfile.open(path) as tar:
                for m in tar.getmembers():
                    safe(Path(m.name))
                    data=tar.extractfile(m).read()
                    assert not any(k in data for k in keys),'Archive credential leak detected (value withheld)'
                    files.append(dict(path=m.name,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
            entry['files']=files
        entries.append(entry)
    (pub/'index.json').write_text(json.dumps(dict(source_commit='0665451598f8659fac11546861da45732cd7cf7f',files=entries,
        exclusions='No raw media, .env, credentials or model weights. No SFT export.',index_self_excluded=True),ensure_ascii=False,indent=2)+'\n')
    checksum=[f"{e['sha256']}  {e['path']}" for e in entries]
    checksum.append(f"{hashlib.sha256((pub/'index.json').read_bytes()).hexdigest()}  index.json")
    (pub/'SHA256SUMS').write_text('\n'.join(checksum)+'\n')
    print(pub,len(entries),'published files')

if __name__=='__main__':
    for name in ('perception_acquisition_20261129','final_validity_check_20261129'):package(name)
