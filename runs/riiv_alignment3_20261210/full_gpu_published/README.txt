RIIV（IELTS）Part 1 全量轮次时间对齐结果（对齐 3，GPU 运行，2026-12-04）

218 人、2,322 轮；needs_review 157 轮（6.8%），123 人无任何需复核轮次。
方法与 40 人试跑验证见 ../published/README.txt（三项预登记判据全部通过）。
每人一个 JSON：每轮 question / answer 起止时间（录像秒）、alignment_source、needs_review、review_reasons。

解包：tar -xJf aligned_turns_218.tar.xz   （得到 people/ 与 run.log）
远端持久副本：/mnt/r6_hdd4t/lhlu/IELTS_2/aligned_turns_20261210/
复现命令：../published/full_gpu.sh（独立 venv /mnt/r6_hdd4t/lhlu/envs/riiv-align，本地模型，HF_HUB_OFFLINE=1）
