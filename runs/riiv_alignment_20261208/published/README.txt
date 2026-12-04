结论：RIIV Part 1 五人完成 CPU 强制对齐，未达到预登记的 95% 门槛。同一批 61 个锚点，起止都在 1 秒内的比例为 23/61（37.7%），旧 ASR 为 11/61（18.0%）。
首末字幕均含答案边界词的子集：对齐 8/12（66.7%），旧 ASR 3/12（25.0%）。这些区间取自字幕显示时刻，无法直接确认发声边界。
needs_review：27/66 轮（40.9%）。

CPU：22.31 分钟完整音频，平均每分钟音频耗时 9.18 秒墙钟、67.07 秒进程 CPU（8 个 PyTorch 线程，Intel Core i5-12600KF）。墙钟包含读取/提取音频、模型发射与对齐，排除模型载入。进程 CPU 不含 FFmpeg/ffprobe 子进程。

误差分布（秒）。每轮指标取两个端点中较大的误差。
口径和方法             有值/总计   ≤1 秒                 中位数   p90     p95     最大
对齐 · 起点 | 61/61 | 36/61（59.0%） | 0.66  4.76  8.30  18.92
旧 ASR · 起点 | 61/61 | 19/61（31.1%） | 2.30  19.00  27.00  38.50
对齐 · 终点 | 61/61 | 37/61（60.7%） | 0.62  4.32  5.96  16.46
旧 ASR · 终点 | 61/61 | 23/61（37.7%） | 1.30  17.50  28.00  43.50
对齐 · 两端合并 | 122/122 | 73/122（59.8%） | 0.64  4.73  6.38  18.92
旧 ASR · 两端合并 | 122/122 | 42/122（34.4%） | 1.94  18.93  27.95  43.50
对齐 · 每轮较大端点误差 | 61/61 | 23/61（37.7%） | 1.56  5.96  12.30  18.92
旧 ASR · 每轮较大端点误差 | 61/61 | 11/61（18.0%） | 3.28  19.50  28.00  43.50

逐人 CPU 耗时
  39 | 音频 267.75s | 墙钟 40.62s | CPU 298.72s | 每分钟墙钟 9.10s | 每分钟 CPU 66.94s | ffmpeg
  64 | 音频 330.81s | 墙钟 49.83s | CPU 369.69s | 每分钟墙钟 9.04s | 每分钟 CPU 67.05s | ffmpeg
  93 | 音频 257.51s | 墙钟 39.72s | CPU 284.99s | 每分钟墙钟 9.26s | 每分钟 CPU 66.40s | ffmpeg
  142 | 音频 256.14s | 墙钟 40.40s | CPU 290.33s | 每分钟墙钟 9.46s | 每分钟 CPU 68.01s | ffmpeg
  113 | 音频 226.44s | 墙钟 34.24s | CPU 252.75s | 每分钟墙钟 9.07s | 每分钟 CPU 66.97s | ffmpeg

产物

- people/{39,64,93,142,113}.json：五人的完整对齐结果。每轮含问题和答案边界、逐词边界、字符帧平均对数概率、词覆盖率、规范化展开和 needs_review。缺少声学支持的词使用 null 时间。
- validation.json：逐锚点误差、原始 ASR 基线、字幕覆盖首尾词子集及逐人耗时。误差分位数使用有值的端点，缺失端点在合格比例中计失败。
- validate_alignment.py：从已发布的尝试 2/3 锚点生成同口径报告。按人和轮去重，重复取尝试 3。参考区间为匹配字幕显示帧向外各延伸 0.25 秒，可能只覆盖答案的一部分。

环境和权重

使用匹配的 PyTorch / TorchAudio 2.6、NumPy、Numba、SoundFile 及 PATH 上的 ffmpeg / ffprobe。
模型：/mnt/r6_hdd4t/lhlu/models/mms_fa/model.pt
来源：https://dl.fbaipublicfiles.com/mms/torchaudio/ctc_alignment_mling_uroman/model.pt
SHA-256：20ef12963ab4924bef49ac4fc7f58ad5da2ee43b2c11bc8c853c9b90ecdbc680
在权重目录执行 `sha256sum -c model.sha256` 可复核。音频使用媒体缓存的完整 WAV，缓存不匹配时从录像提取。整个试跑和验证未调用 LLM API。

从仓库根目录复验五人

  python runs/riiv_alignment_20261208/published/validate_alignment.py --pilot \
    --alignment-dir runs/riiv_alignment_20261208/published/people \
    --output runs/riiv_alignment_20261208/published/validation.json

在沙箱外的 GPU 主机运行全量（218 人）

  python scripts/align_riiv_transcripts.py --all --device auto \
    --output-dir runs/riiv_alignment_20261208/full/people

auto 检测到 CUDA 时使用 GPU，否则使用 CPU。为保证全量仅在 GPU 上运行，可将 --device auto 改为 --device cuda。沙箱内只运行了五人。

全量完成后的验证命令（预计输入为 218 人、2,322 轮）

  python runs/riiv_alignment_20261208/published/validate_alignment.py \
    --alignment-dir runs/riiv_alignment_20261208/full/people \
    --output runs/riiv_alignment_20261208/full/validation.json
