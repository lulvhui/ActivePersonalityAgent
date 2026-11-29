"""Execute unmodified amp.cli, saving API call metadata/raw responses for audit."""
import atexit
import os
from pathlib import Path
import runpy
import sys
ROOT=Path.cwd()
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'runs/perception_acquisition_20261129/published/scripts'))
from acquire import load_credentials
load_credentials()
from amp import backend
from amp.common import write_json,parse_json,digest
original=backend.QwenAPIBackend.__init__
instances=[]
log_dir=Path(os.environ['VALIDATION_LOG_DIR'])
log_dir.mkdir(parents=True,exist_ok=True)

def init(self,*args,**kwargs):
    kwargs.setdefault('generation_log_dir',str(log_dir/'generations'))
    original(self,*args,**kwargs)
    instances.append(self)
backend.QwenAPIBackend.__init__=init
# resample candidates already retain decisions/messages; ablate_final discards them.
# Preserve ablation request inputs without changing the request or generation.
if 'curate-ablate' in sys.argv:
    original_generate=backend.QwenAPIBackend.generate
    def generate(self,messages,kind,step,parse=True):
        payload=None
        for message in messages:
            if not isinstance(message.get('content'),list):continue
            for part in message['content']:
                if part.get('type')!='text':continue
                try:obj=parse_json(part['text'])
                except (ValueError,TypeError):continue
                if isinstance(obj,dict) and 'memory' in obj:payload=obj
        assert payload is not None,'Final request lacks Memory payload'
        # Legacy field name below contains the 24-hex amp.common.digest fingerprint, not a full SHA256.
        write_json(log_dir/'request_inputs'/f'{len(self.calls):04d}.json',dict(kind=kind,step=step,
            memory_view_sha256=digest(payload.get('memory')),messages=messages))
        return original_generate(self,messages,kind,step,parse=parse)
    backend.QwenAPIBackend.generate=generate
atexit.register(lambda:write_json(log_dir/'api_calls.json',[c for b in instances for c in b.calls]))
runpy.run_module('amp.cli',run_name='__main__')
