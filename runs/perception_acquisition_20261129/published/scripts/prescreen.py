"""Run the requested real local Judge through the unchanged curation CLI."""
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path.cwd()
RUN=ROOT/'runs/perception_acquisition_20261129'
PUB=RUN/'published'
os.environ['PATH']=str(Path(sys.executable).parent)+os.pathsep+os.environ['PATH']
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
os.environ.setdefault('NUMBA_CACHE_DIR','/mnt/r6_hdd4t/lhlu/ActivePersonalityAgent/cache/numba')
os.environ.setdefault('XDG_CACHE_HOME','/mnt/r6_hdd4t/lhlu/ActivePersonalityAgent/cache/runtime')
cmd=[sys.executable,str(PUB/'scripts/prescreen_cli_logged.py'),'--config',str(PUB/'config.json'),'curate-prescreen',
     '--trajectories',str(RUN/'complete_trajectories.json'),'--output',str(RUN/'prescreen'),
     '--judge-model','/mnt/r6_hdd4t/lhlu/ActivePersonalityAgent/models/Qwen2.5-Omni-7B',
     '--sample-rate','0.2']
with (RUN/'prescreen.log').open('w') as log:
    p=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
(RUN/'prescreen_exit_code.txt').write_text(str(p.returncode)+'\n')
raise SystemExit(p.returncode)
