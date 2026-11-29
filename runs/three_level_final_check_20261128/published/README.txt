结论：仅改档位不能改善。
合并 accuracy：A=0.2833，B=0.3000，始终 medium=0.4000，Train 三分位众数=0.5000。
预登记三项判定：{'accuracy_increased': True, 'at_least_medium': False, 'N_not_collapsed': False}；n=6，仅为方向性证据。
人工比较纳入行数：human_annotation_results.csv=0, second_review_results.csv=0；详见 report.json。

单元测试：OK，195 tests，skipped=9。
合并 ordinal MAE：A=0.9000，B=0.8667。
N 预测分布：A={'low': 12, 'medium': 0, 'high': 0, 'null': 0}；B={'low': 12, 'medium': 0, 'high': 0, 'null': 0}。
两次重复合并一致率：A=0.8667，B=0.8667。
实际执行24次Final；Jev及重做观察均为0。每次逐特质结果见 final_predictions.jsonl，所有逐特质指标见 report.json。

复现：在仓库根目录 PYTHONPATH=. python <published>/scripts/run_final.py --prepare-only；配置 DASHSCOPE_API_KEY 后去掉 --prepare-only；随后 PYTHONPATH=. python <published>/scripts/evaluate.py。已有 final_calls.json 时拒绝重跑，避免重复API开销。

以下为原样保留的运行前预登记（“待运行”指登记时状态）：

结论：待运行；以下为 API 调用前的预登记，完成后在此段前追加结论。

预登记：三档 Final + IELTS Train 三分位标签
登记时间：2026-11-29（目录名沿用任务日期 20261128）。代码基线 74d5f2cf3745baea298a62faea71bae2b352f9ba。

输入选择（完全不看标签）：仅检查本仓库 seed_c56ec92 和 grounded_3b8543d 的归档。
seed 人 106、167、183 各选最新 complete 的重复轨迹，优先 r2；没有 complete 才取最新 partial。
grounded 人 138、176、193 各取 complete；无 complete 则取 partial 并显式报告。
complete 根据 summary.status 与 trajectory.run_status 检查；重复按 r 编号排序，不按预测或标签选择。
冻结原始 Memory，不经过人工删改，不重做观察。只向 Final 传递原 resample_final 使用的字段；不传整条轨迹、旧 Final、标签或人工比较。

两组各 6 人、每人 k=2，共 24 次真实 Final API 调用；顺序按人、k、A/B 交替。
A：现有五档 LEVELS。B：仅运行时替换 amp.agent、amp.perception、amp.state.LEVELS 为 [low,medium,high]；结束后恢复。
使用 amp.curation.resample_final -> ActiveAgent.final_stage，和 curate-final 相同路径。
两组完全同一 config（选中 106_r2 归档内 config），qwen3.8-omni-flash、8192 max_tokens、reasoning_effort=medium、官方 Aliyun endpoint。
不调用 Jev，不重跑感知；backend 只接受 final 与纯文本。保留原配置 max_validation_attempts，但每个槽最多发送 1 次 API，拒绝额外格式修复以严格限制 24 次；错误/null 不补采。
服务端随机性沿用 QwenAPIBackend 默认，不另设温度或 seed；重复不保证不同。

真值仅由独立 evaluate.py 读取：现有 runs/data/train.jsonl 内 IELTS Train 全体、逐特质 raw 值；以与 amp/data.py 相同的 (n-1)*q 线性插值计算 1/3、2/3，bisect_right，ties 同档。
只读为本实验必需的既有 Train manifest，不扫描其父目录；记录 SHA256。
A 输出 very_low/low -> low、medium -> medium、high/very_high -> high。
每组、每特质及合并报告 accuracy（null 计错）、MAE（只计非空）、预测分布、Spearman(raw,预测)（ties 平均秩，常数返回 null）、重复一致率（含 null==null，同时另报非空配对）。
合并 raw Spearman 混有跨特质尺度差异，不能解释为特质内排序；重复单位是同一个人，n=6。
基线：始终 medium，以及全 IELTS Train 三分位众数（并列取较低档），在相同六人计算；不在六人内拟合众数。
人工比较：仅 human_annotation_results.csv 与 second_review_results.csv 中两端均在六人内的行。分别使用 human_winner / final_winner，不使用 ai_winner；按文件分别统计，避免把二审当独立新证据；预测 ties 与弃权对有方向的人类判断计不一致，另报覆盖/严格有序率。逐对、逐重复报告，少量比较如实说明。

预登记判定（不得事后修改）：B 合并 accuracy 严格高于 A（合并后），且不低于始终 medium 基线，且 B 的 N 非空预测不再全部同档，三项同时满足才判为“三档改善”；否则判为“仅改档位不能改善”。缺失输入或 API 未完成时不作该科学判定，报告执行受阻。
只作方向性证据，不估计泛化性能，不批准训练数据。

发布范围：README.txt、report.json、Final 每特质等级与最多 400 字符 reasoning 摘要、输入哈希/状态、脚本和单元测试汇总；不发布媒体、完整 Memory、完整请求、完整轨迹或凭据。
Git：原 .git 只读；已用 /tmp/three-level-final-git 元数据副本 git pull --ff-only，确认 origin 分支与工作区基线均为 74d5f2c。最终本地提交保存在该 Git 元数据目录。
