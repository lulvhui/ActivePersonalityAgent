"""Pass-through logging for real local Judge; does not change generation or verdicts."""
from pathlib import Path
import runpy
import sys
ROOT=Path.cwd()
sys.path.insert(0,str(ROOT))
from amp import backend
from amp.common import write_json
from amp.judge import MultimodalJudge
RUN=ROOT/'runs/perception_acquisition_20261129'
original_init=backend.QwenBackend.__init__
original_check=MultimodalJudge.check_records


def init(self,*args,**kwargs):
    kwargs.setdefault('generation_log_dir',str(RUN/'prescreen_local_generations'))
    original_init(self,*args,**kwargs)
    # This CPU has AVX2 but no BF16 arithmetic; FP32 uses the same loaded checkpoint
    # values while avoiding software BF16 matmul. No quantization or AMP source edits.
    if not self.torch.cuda.is_available():
        self.model.float()
        self.policy=self.model.thinker
    write_json(RUN/'prescreen_runtime.json',dict(device=str(self.policy.device),dtype=str(self.policy.dtype),
        cpu_fp32_fallback=not self.torch.cuda.is_available(),checkpoint_unchanged=True))
    print('Local Judge loaded; device:',self.policy.device,'dtype:',self.policy.dtype,flush=True)


def check(self,trajectory):
    result=original_check(self,trajectory)
    write_json(RUN/'prescreen_checkpoints'/f"{trajectory['sample_id'].replace(':','_')}.json",result)
    return result

backend.QwenBackend.__init__=init
MultimodalJudge.check_records=check
runpy.run_module('amp.cli',run_name='__main__')
