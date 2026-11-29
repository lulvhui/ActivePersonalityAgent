结论：这是自动验证，不是人工审核；不得导出 SFT。
全部 keep 仅由 auto_validation_only 填写，感知未获人工审核；逐特质 supported/unsupported 全部留空。
6 人冻结 Memory，K=4，共 24 个 Final。自动两道检查通过 7/30 个特质；整条 Final 的五特质自动全通过 0/6。这不表示其证据有效，也不构成 SFT 接纳。
N 的 24 个候选全部 low，6 次 ablation 均 unchanged。样本内 Train 三分位准确率：自动通过组 1/7，未通过组 10/23；无符合双端限制的人工比较对。样本很少，不能证明筛选改善或损害准确率。

API 调用：{'curate-final': 24, 'curate-ablate': 30}。实际候选协议状态：{'generated': 24}。

O: 所选 stability=6/6；ablation={'changed': 3, 'unchanged': 3, 'uncited': 0, 'null': 0}；两道通过=3/6；全部候选等级={'high': 3, 'medium': 13, 'low': 8}；低/中/高/null 档={'very_low_or_low': 8, 'medium': 13, 'high_or_very_high': 3, 'null': 0}；最大单等级占比=54.2%，>=80% 塌缩描述标记=False。
C: 所选 stability=6/6；ablation={'changed': 1, 'unchanged': 5, 'uncited': 0, 'null': 0}；两道通过=1/6；全部候选等级={'medium': 21, 'low': 2, 'high': 1}；低/中/高/null 档={'very_low_or_low': 2, 'medium': 21, 'high_or_very_high': 1, 'null': 0}；最大单等级占比=87.5%，>=80% 塌缩描述标记=True。
E: 所选 stability=6/6；ablation={'changed': 2, 'unchanged': 4, 'uncited': 0, 'null': 0}；两道通过=2/6；全部候选等级={'medium': 13, 'low': 11}；低/中/高/null 档={'very_low_or_low': 11, 'medium': 13, 'high_or_very_high': 0, 'null': 0}；最大单等级占比=54.2%，>=80% 塌缩描述标记=False。
A: 所选 stability=6/6；ablation={'changed': 1, 'unchanged': 5, 'uncited': 0, 'null': 0}；两道通过=1/6；全部候选等级={'medium': 16, 'high': 8}；低/中/高/null 档={'very_low_or_low': 0, 'medium': 16, 'high_or_very_high': 8, 'null': 0}；最大单等级占比=66.7%，>=80% 塌缩描述标记=False。
N: 所选 stability=6/6；ablation={'changed': 0, 'unchanged': 6, 'uncited': 0, 'null': 0}；两道通过=0/6；全部候选等级={'low': 24}；低/中/高/null 档={'very_low_or_low': 24, 'medium': 0, 'high_or_very_high': 0, 'null': 0}；最大单等级占比=100.0%，>=80% 塌缩描述标记=True。

完整的全候选 stability、按候选 index 的等级分布、所选等级及逐条特质结果见 report.json 与 automatic_trait_results.json。
chosen 规则固定且不看标签：各特质 stability 通过数最多，并列取最小 index。
原始 Memory 与 resample Memory 的发现文本及来源完全一致；现有流程仅添加 semantic_review 元数据，该字段不进入 Final Memory 视图；实际 Final Memory 输入也已逐人比对完全一致，指纹见 frozen_memory_check.json。
null 按现有门禁算 ablation 通过，但它代表弃权，不是成功证明了证据依赖。准确率排除 null，另报覆盖率。
curate-export 未调用，避免自动 keep 被导出为感知 SFT。对真实候选直接检查 final_gate；逐特质审核为空时均应拒绝。
API 适配器未发送 temperature；命令的 --temperature 只影响本地 backend，API ablation 的随机性未严格控制。

离线诊断（只有此阶段使用标签；生成、chosen、ablation 已先冻结）：
Train 三分位 passed: correct=1/7，accuracy=0.14285714285714285，null=0/7；固定等级映射敏感性准确率=0.2857142857142857。
Train 三分位 not_passed: correct=10/23，accuracy=0.43478260869565216，null=0/23；固定等级映射敏感性准确率=0.34782608695652173。
主分析：以既有 Train 五分位中心将预测五等级转到原始分数，再按 Train 原始标签的 1/3、2/3 分位分类；等于边界进入较高档。固定 [0,0,1,2,2] 映射作为敏感性分析。逐特质和边界见 offline_diagnostics.json。
人工比较对：human_annotation_results.csv: 扫描 1635 行，符合双端均在这六人中的对 0 行；second_review_results.csv: 扫描 300 行，符合双端均在这六人中的对 0 行。一致率及两组差异均不可估计；不能将零个对记成 0% 一致率。
只有 6 位 Train 人物，特质和比较对不独立；样本很少，观察到的差异不足以证明自动筛选提高准确率或排序一致率。

代码层面发现：[]；未修改 amp/。
没有执行训练或导出 SFT，没有填写任何人工结论。
archives/frozen_inputs.tar.xz 保存原始 6 人轨迹及 auto_validation_only reviews；archives/final_validation.tar.xz 保存候选、空白人工模板、自动 chosen、ablation 与原始 API 响应/usage。
index.json 含归档及其成员的 SHA256，SHA256SUMS 可校验发布文件。未打包原始媒体、凭据或模型权重。
scripts/ 提供准备、带日志的原始 CLI 调用、固定选择、统计与离线诊断。请使用新输出目录重现，避免覆盖已冻结结果。
测试：python -m unittest discover -s tests，见 logs/unit_tests.log。
源版本 0665451598f8659fac11546861da45732cd7cf7f。当前会话 .git 只读，提交使用 /tmp/apa-0665451-git；工作树 /tmp/apa-0665451。
