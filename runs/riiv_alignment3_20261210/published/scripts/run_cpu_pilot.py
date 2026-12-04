#!/usr/bin/env python3
"""Run the frozen 40-person CPU pilot in two queues."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from contextlib import ExitStack

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))
from scripts.align_riiv_transcripts import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    cohort = json.loads((OUT / "cohort.json").read_text(encoding="utf-8"))
    people = cohort["repeated_20"] + cohort["additional_20"]
    queues = [people[::2], people[1::2]]
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="8", HF_HUB_OFFLINE="1")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with ExitStack() as files:
        processes = []
        for index, queue in enumerate(queues, 1):
            log = files.enter_context((args.output_dir / f"cpu_queue_{index}.log").open("w", encoding="utf-8"))
            command = [sys.executable, str(ROOT / "scripts/align_riiv_transcripts.py"),
                       "--mode", "retranscribe", "--device", "cpu", "--cpu-threads", "8",
                       "--people", *queue, "--output-dir", str(args.output_dir / "people")]
            processes.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env))
        statuses = [process.wait() for process in processes]
    write_json(args.output_dir / "cpu_run.json",
               dict(wall_seconds=time.perf_counter() - started, queues=queues, exit_codes=statuses,
                    cpu_threads_per_queue=8, includes_model_loading=True))
    if any(statuses):
        raise SystemExit(f"CPU queues exited with statuses {statuses}. See logs in {args.output_dir}")


if __name__ == "__main__":
    main()
