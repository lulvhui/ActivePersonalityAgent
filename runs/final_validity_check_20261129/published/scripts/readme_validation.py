"""Write conclusions first, after automatic and offline diagnostic reports exist."""
from pathlib import Path
import sys
ROOT=Path.cwd()
sys.path.insert(0,str(ROOT))
from amp.common import read_json
PUB=ROOT/'runs/final_validity_check_20261129/published'
r=read_json(PUB/'report.json')
lines=['结论：这是自动验证，不是人工审核；不得导出 SFT。',
    '全部 keep 仅由 auto_validation_only 填写，感知未获人工审核；逐特质 supported/unsupported 全部留空。',
    f"6 人冻结 Memory，K=4，共 {r['candidate_count']} 个 Final。自动两道检查通过 {r['overall_two_checks_pass']['n']}/{r['overall_two_checks_pass']['denominator']} 个特质；整条 Final 的五特质自动全通过 {r['whole_final_automatic_checks_pass']['n']}/{r['whole_final_automatic_checks_pass']['denominator']}。这不表示其证据有效，也不构成 SFT 接纳。",'',
    f"API 调用：{r['api_calls']}。实际候选协议状态：{r['candidate_protocol_status']}。",'']
for trait,m in r['per_trait'].items():
    s=m['stability_selected'];a=m['automatic_two_checks_pass']
    lines.append(f"{trait}: 所选 stability={s['n']}/{s['denominator']}；ablation={m['ablation_status_counts']}；两道通过={a['n']}/{a['denominator']}；全部候选等级={m['candidate_levels']}；低/中/高/null 档={m['level_band_counts']}；最大单等级占比={m['largest_level_share']:.1%}，>=80% 塌缩描述标记={m['collapse_at_80_percent']}。")
lines+=['','完整的全候选 stability、按候选 index 的等级分布、所选等级及逐条特质结果见 report.json 与 automatic_trait_results.json。',
    'chosen 规则固定且不看标签：各特质 stability 通过数最多，并列取最小 index。',
    '原始 Memory 与 resample Memory 的发现文本及来源完全一致；现有流程仅添加 semantic_review 元数据，该字段不进入 Final Memory 视图；实际 Final Memory 输入也已逐人比对完全一致，指纹见 frozen_memory_check.json。',
    'null 按现有门禁算 ablation 通过，但它代表弃权，不是成功证明了证据依赖。准确率排除 null，另报覆盖率。',
    'curate-export 未调用，避免自动 keep 被导出为感知 SFT。对真实候选直接检查 final_gate；逐特质审核为空时均应拒绝。',
    'API 适配器未发送 temperature；命令的 --temperature 只影响本地 backend，API ablation 的随机性未严格控制。','']
d=r.get('offline_diagnostics')
if d:
    overall=d['train_tertile_accuracy']['overall']
    lines.append('离线诊断（只有此阶段使用标签；生成、chosen、ablation 已先冻结）：')
    for group,m in overall.items():
        lines.append(f"Train 三分位 {group}: correct={m['correct']}/{m['covered']}，accuracy={m['accuracy']}，null={m['null']}/{m['total']}；固定等级映射敏感性准确率={m['fixed_mapping_accuracy']}。")
    lines.append('主分析：以既有 Train 五分位中心将预测五等级转到原始分数，再按 Train 原始标签的 1/3、2/3 分位分类；等于边界进入较高档。固定 [0,0,1,2,2] 映射作为敏感性分析。逐特质和边界见 offline_diagnostics.json。')
    pairs=d['human_pair_consistency']['sources']
    lines.append('人工比较对：'+ '；'.join(f"{Path(source['path']).name}: 扫描 {source['rows_scanned']} 行，符合双端均在这六人中的对 {source['qualifying_rows']} 行" for source in pairs)+'。一致率及两组差异均不可估计；不能将零个对记成 0% 一致率。')
    lines.append('只有 6 位 Train 人物，特质和比较对不独立；样本很少，观察到的差异不足以证明自动筛选提高准确率或排序一致率。')
lines+=['',f"代码层面发现：{r['code_findings']}；未修改 amp/。",'没有执行训练或导出 SFT，没有填写任何人工结论。',
    'archives/frozen_inputs.tar.xz 保存原始 6 人轨迹及 auto_validation_only reviews；archives/final_validation.tar.xz 保存候选、空白人工模板、自动 chosen、ablation 与原始 API 响应/usage。',
    'index.json 含归档及其成员的 SHA256，SHA256SUMS 可校验发布文件。未打包原始媒体、凭据或模型权重。',
    'scripts/ 提供准备、带日志的原始 CLI 调用、固定选择、统计与离线诊断。请使用新输出目录重现，避免覆盖已冻结结果。',
    '测试：python -m unittest discover -s tests，见 logs/unit_tests.log。',
    '源版本 0665451598f8659fac11546861da45732cd7cf7f。当前会话 .git 只读，提交使用 /tmp/apa-0665451-git；工作树 /tmp/apa-0665451。']
if d:
    primary=d['train_tertile_accuracy']['overall']
    lines.insert(3,f"N 的 24 个候选全部 low，6 次 ablation 均 unchanged。样本内 Train 三分位准确率：自动通过组 {primary['passed']['correct']}/{primary['passed']['covered']}，未通过组 {primary['not_passed']['correct']}/{primary['not_passed']['covered']}；无符合双端限制的人工比较对。样本很少，不能证明筛选改善或损害准确率。")
(PUB/'README.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
