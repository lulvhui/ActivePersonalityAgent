"""Render the study conclusion from the independently verifiable JSON report."""

import re

from cohort import OUT, ROOT, read

HEADING = "**执行结果与结论**"


def percent(value):
    return "—" if value is None else f"{100 * value:.2f}%"


def signed(value):
    return "—" if value is None else f"{100 * value:+.2f}".replace("-", "−")


def interval(result):
    return "[{}, {}]".format(*(signed(x) for x in result["ci95"])) if result["ci95"] is not None else "—"


def score(result):
    return f"{result['correct']}/{result['turns']}（{percent(result['accuracy'])}）"


def render(report):
    calls = report["api_calls"]
    summary = [HEADING, "", report["conclusion"], ""]
    metrics = report["metrics"]
    if metrics:
        scores = metrics["overall"]["accuracy"]
        overall = metrics["overall"]
        primary = overall["c2l_minus_c1"]
        secondary = overall["c2_minus_c1"]
        two_way = metrics["two_way_c2l_minus_c1"]
        pooled = metrics["pooled_reversal_minus_c2l"]
        summary.extend([
            f"主分析有 {primary['people']} 人、{primary['turns']} 个有效配对回答。C1 为 {score(scores['C1'])}，"
            f"C2L 为 {score(scores['C2L'])}。同轮 C2L−C1 为 **{signed(primary['difference'])} 个百分点**，"
            f"按目标人物整簇 bootstrap 的 95% CI 为 **{interval(primary)}**。"
            f"双向聚类使用 {two_way['target_people']} 名目标人物和 {two_way['donor_people']} 名干扰人物，"
            f"95% CI 为 **{interval(two_way)}**。",
            "",
            f"C2 为 {score(scores['C2'])}。C2−C1 为 {signed(secondary['difference'])} 个百分点"
            f"（{secondary['turns']} 个配对，95% CI {interval(secondary)}）。随机水平为 25.00%，"
            f"C1 与随机水平之差为 {signed(overall['c1_minus_random'])} 个百分点。",
            "",
            f"五个特质等权合并的反转效应（C3 均值 − C2L）为 "
            f"**{signed(pooled['difference'])} 个百分点**，95% CI **{interval(pooled)}**。"
            f"逐特质均使用各自可反转且有有效响应的配对回答。",
            "",
            "| 特质 | 反转条件准确率 | 可反转配对人／轮 | C3−C2L（百分点） | 95% CI | 判定 |",
            "|---|---:|---:|---:|---:|---|",
        ])
        for trait, effect in overall["reversals_minus_c2l"].items():
            summary.append(f"| {trait} | {score(scores[effect['condition']])} | "
                           f"{effect['people']}／{effect['turns']} | {signed(effect['difference'])} | "
                           f"{interval(effect)} | {effect['assessment']} |")
        plan = report["option_plan"]
        labels = plan["guidance_distribution"]
        matches = plan["match_levels"]
        prepared_labels = plan["prepared_guidance_distribution"]
        missing = sum(report["missing_outcomes"].values())
        summary.extend([
            "",
            f"选择阶段共 {plan['people']} 人、{plan['trials']} 题，均为脚本题。准备阶段成功标注 "
            f"{sum(prepared_labels.values())} 轮，具体 {prepared_labels.get('concrete', 0)} 轮、抽象 "
            f"{prepared_labels.get('abstract', 0)} 轮。实际选择中具体 {labels.get('concrete', 0)} 题、"
            f"抽象 {labels.get('abstract', 0)} 题。{matches.get('requirement_exact', 0)} 题完全匹配，"
            f"{matches.get('requirement_relaxed', 0)} 题放宽具体／抽象，{len(plan['excluded'])} 题因干扰不足排除。"
            f"有 {plan['trials_with_duplicate_description']} 题出现重复选项文字，"
            f"{missing} 个条件结果缺失。{report['preparation']['folds_with_specific_clue']} 折的泛化信念"
            "含登记的考官或设备相关词。完整引导分层和匹配分层见报告。",
            "",
        ])
    if report["ielts"] is not None:
        count = report["ielts"]["usable_attempt2_anchor_rule"]
        summary.extend([f"可选 IELTS 样本按原锚定规则筛得 {count} 名可用人物，低于 15 人门槛。", ""])
    stages = calls["stages"]
    stage_names = {"abstract": "信念泛化", "guidance": "引导分类", "rewrite": "行为改写", "choice": "选择"}
    stages_text = "、".join(f"{label} {sum(stages.get(stage, {}).values()):,} 次"
                           for stage, label in stage_names.items())
    statuses = [row for name, row in stages.items() if name != "final"]
    failure_count = sum(row.get("schema_failure", 0) for row in statuses)
    error_count = sum(row.get("api_error", 0) for row in statuses)
    summary.extend([
        f"共 {calls['total']:,} 次请求，教师 Final {calls['final']} 次，文本 {calls['text']:,} 次"
        f"（{stages_text}）。文本含 {failure_count} 次结构校验失败和 {error_count} 次 API 错误。"
        f"教师有效 {stages.get('final', {}).get('generated', 0)} 次，"
        f"截断 {stages.get('final', {}).get('truncated', 0)} 次。"
        f"{report['preparation']['fold_exclusions'].get('final_failed', 0)} 折因教师输出不可用排除，"
        f"{report['preparation']['fold_exclusions'].get('abstract_failed', 0)} 折因信念泛化失败排除。",
        "",
    ])
    log = (OUT / "unit_tests.log").read_text()
    match = re.search(r"Ran (\d+) tests.*?OK \(skipped=(\d+)\)", log, re.S)
    if match:
        total, skipped = match.groups()
        summary.extend([f"仓库单测运行 {total} 项，跳过 {skipped} 项，其余通过。", ""])
    return summary


def main():
    report = read(OUT / "report.json")
    summary = render(report)
    files = [
        "report.json                  全部区间、准确率、调用计数与分层",
        "sample.json                  抽样池、冻结样本及来源哈希",
        "offline_plan.json            奇偶折、Memory 删除与离线预算",
        "mapping/                     逐条 Memory 映射及回答索引",
        "mapping_spotcheck.json       10 条文本核验",
        "ielts_count.json             次复现可用人数",
        "prepared.json                未人工修改的信念、引导与行为输出",
        "option_plan.json             四选一来源、匹配、适用条件、选项与预算",
        "calls/ 与 final_responses/   逐次请求、原始响应及本地校验",
        "choices.json                 逐轮逐条件判分",
        "scripts/ 与 unit_tests.log   重算、核验脚本及单测结果",
    ]
    root_path = OUT.relative_to(ROOT)
    doc = ROOT / "docs/world_model_integration.md"
    section = "\n".join([*summary, f"产物位于 `{root_path}/`。", ""])
    prefix = doc.read_text().split(HEADING, 1)[0].rstrip()
    doc.write_text(prefix + "\n\n" + section)
    commands = [
        f"在仓库根目录运行 python {root_path}/scripts/replication_report.py 重算报告。",
        f"运行 python {root_path}/scripts/validate_run.py 核对请求与判分。",
    ]
    (OUT / "README.txt").write_text("\n".join(["结论", "", *summary[2:], "文件", "", *files, "", *commands, ""]))


if __name__ == "__main__":
    main()
