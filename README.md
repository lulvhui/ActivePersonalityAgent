# ActivePersonalityAgent

从访谈的原始音频、视频和转写中主动读取证据，输出大五人格判断与带来源的情境化解释。主程序只有一条观察流程，候选由模型提出，由程序调度。

```text
访谈 → 全局粗扫 → 候选池 → Select → Observe → Memory → Final
                  ↑                    │
                  └──── 细化候选 ──────┘
```

## 快速开始

在仓库根目录执行。需要 Python 3.10 或更高版本。合成测试不加载模型，不读取真实访谈，也不调用外部服务。

```bash
python -m amp.cli smoke --output runs/smoke.json
python -m amp.cli doctor
```

本地推理需要 CUDA、FFmpeg、模型权重和数据。安装脚本使用独立的 Conda 环境。已有环境可以直接激活。

```bash
bash scripts/setup_local_omni3b.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate active-personality
bash scripts/test_local_omni3b.sh --check-only
```

将配置中的 `model` 和 `data_root` 指向本地权重和数据根目录。配置路径相对仓库根目录解析。代码仓库不包含权重、访谈、标签、凭据和运行结果。

| 配置 | 模型 | 粗扫 | 主动读取视频 | 最大步数 |
|---|---|---|---|---|
| [默认配置](configs/default.json) | Qwen2.5-Omni-7B | 20 秒一段，1 FPS | 1 FPS | 16 |
| [本地配置](configs/local_omni3b.json) | Qwen2.5-Omni-3B | 20 秒一段，1 FPS | 2 FPS | 16 |

```bash
python -m amp.cli prepare --output runs/data
python -m amp.cli --config configs/local_omni3b.json infer \
  --manifest runs/data/dev.jsonl --dataset IELTS --limit 1 --output runs/ielts
python -m amp.cli evaluate --manifest runs/data/dev.jsonl \
  --trajectories runs/ielts/trajectories.json --output runs/metrics.json
```

`prepare` 读取既有按人划分的数据，生成 Train、Dev、Test 清单、分档边界和审计信息。RecruitView 推理按人拼接多个问答，保留题目与时间映射。仅有回答级标注时，不用它代替人物级标签。评价需使用与推理单位和样本 ID 对应的清单。

## 从候选到人格判断

1. **全局粗扫**遍历整场媒体和转写。音视频窗口相同时联合读取。模型返回概述和可为空的候选数组。程序为候选绑定真实窗口与来源，粗扫摘要不会自动写入 Memory。
2. **Select** 优先执行预算内的粗扫候选，再按提出顺序执行细化候选。同一物理读取保留多个线索。队列耗尽、剩余时长不足或达到步数上限时结束，无需模型生成选择动作。可用 `--max-steps` 和 `--budget-seconds` 控制预算。
3. **Observe** 读取对应片段，记录可观察行为与情境，并可提出细化请求。程序将父片段的局部秒数转换为媒体时间，检查边界、可用模态与重复请求。未经验证的 ASR 时间只作检索提示。
4. **Memory** 逐次保存模型原文、来源和 M 编号。后续推理仅读取观察正文。候选和目标属于计划，重叠窗口可能描述同一行为。
5. **Final** 输出 O 开放性、C 尽责性、E 外向性、A 宜人性、N 神经质。每维取 `very_low`、`low`、`medium`、`high`、`very_high` 或证据不足时的 `null`。情境表现引用真实的 M 编号。解释需区分个人自述、现场行为和情境要求。

粗扫输出示例

```json
{"summary":"考生提到一次团队分工。","candidates":[{"hint":"考生提到重新分配任务","goal":"核对调整分工时的具体回应"}]}
```

Observe 输出示例

```json
{"observations":["考生自述在组员缺席后重新分配了任务。"],"candidates":[]}
```

结果目录下的 `trajectories.json` 包含观察来源、Memory、候选状态、停止原因、五维结果和成本。`rejected.json` 记录未完成或被筛除的样本。解读指标时同时看预测覆盖率、拒答和来源引用有效性。引用存在只说明可以追溯来源。

## 同一流程的教师采集与训练

默认使用本地后端。需要试用托管教师时，将 `.env.example` 复制为本地 `.env`，设置对应地域的 `DASHSCOPE_API_KEY` 和 `DASHSCOPE_BASE_URL`。下例仅准备本地计划，先用清单内实际 ID 替换示例 ID。只有取得媒体外发许可后才可把 `--prepare-only` 改为 `--allow-external`。

```bash
bash scripts/test_api_teacher.sh --manifest runs/data/train.jsonl \
  --sample-id IELTS:71 --prepare-only --output runs/teacher_preview
```

诊断轨迹默认未经审核。训练教师使用 Train 人物、独立多模态 Judge 和不同于策略的检查点。审核检查实际媒体来源、记录指纹和 Final 支持程度。真实标签只参与离线筛选、评价和训练，策略输入不含标签。

```bash
python -m amp.cli teacher --manifest runs/data/train.jsonl --dataset IELTS \
  --judge-model /path/to/judge --best-of 4 --output runs/teacher
python -m amp.cli export-sft --trajectories runs/teacher/trajectories.json \
  --tokenizer /path/to/student --output runs/sft.jsonl
python -m amp.cli sft --data runs/sft.jsonl --output runs/sft
```

SFT 只监督实际生成的粗扫、Observe 和 Final。可选的 `rl` 使用冻结的 SFT 参考策略和同一输入的多条轨迹。观察段奖励取决于实际来源是否支持对应记录。程序调度不产生训练 token。执行 `python -m amp.cli rl --help` 查看参数。

## 代码与验证

| 文件 | 职责 |
|---|---|
| [agent.py](amp/agent.py) | 调度、观察、停止条件和最终推理 |
| [perception.py](amp/perception.py)、[state.py](amp/state.py) | 候选、来源、观察协议和 Memory |
| [media.py](amp/media.py)、[provenance.py](amp/provenance.py) | 媒体裁切与来源追踪 |
| [backend.py](amp/backend.py) | 本地推理和可选的托管教师 |
| [data.py](amp/data.py)、[evaluate.py](amp/evaluate.py) | 数据划分与指标 |
| [judge.py](amp/judge.py)、[train.py](amp/train.py)、[teca.py](amp/teca.py) | 来源审核、教师筛选和训练 |

```bash
python -m unittest discover -s tests
python -m amp.cli --help
```
