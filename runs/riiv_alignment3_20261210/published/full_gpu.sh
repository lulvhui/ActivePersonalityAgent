#!/usr/bin/env bash
set -euo pipefail
export PATH=/mnt/r6_hdd4t/lhlu/ActivePersonalityAgent/.local-tools/ffmpeg/bin:$PATH
align_py=/mnt/r6_hdd4t/lhlu/envs/riiv-align/bin/python
cuda_lib=$("$align_py" -B -c 'from pathlib import Path; import torch; p = Path(torch.__file__).resolve().parents[1] / "nvidia"; print(":".join(str(p / n / "lib") for n in ("cublas", "cudnn", "cuda_runtime")))')
export LD_LIBRARY_PATH="$cuda_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
HF_HUB_OFFLINE=1 "$align_py" -B scripts/align_riiv_transcripts.py --mode retranscribe --device cuda --all \
  --output-dir runs/riiv_alignment3_20261210/full_gpu/people
