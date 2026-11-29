结论：新判定在自动层面把可通过的特质从 7/30 提高到 30/30（完整 Final 0/6 → 6/6），但这一增加完全来自 7B Judge 的依据判定，而 Judge 对 27/27 个待判特质全部给出 regrounded、理由多为套话，未显示区分能力，不能据此认定合法 Final 增加。

设置：源 5baefae。离线回放 final_validity_check_20261129 的 30 次去证据原始响应（无新 API 调用），30/30 的删除后 Memory、删除记录与 level_after 与原结果一致（replay_audit.json）。curate-ground 由本地 Qwen2.5-Omni-7B 在 GPU 上运行（沙箱外），只看文本，不看标签。感知仍为 auto_validation_only 全 keep，逐特质 supported/unsupported 人工审核为空，不得导出 SFT。

新 status：level_changed 2、abstained 1、needs_grounding_review 27；旧规则 7 个 changed 中有 4 个等级仍在 K=4 重采样范围内，改为待依据判定。
Judge 依据判定：27/27 regrounded（O 5、C 6、E 4、A 6、N 6）。

N 的 6 例（grounding_packet.md 最前）：删除引用后，N=low 全部转而依据其他记录中的"无坐立不安、无可见紧张、姿态平稳、流畅"等描述，即没有出现某种行为及情境要求的镇定；167 删除的记录包含自述在镜头前会尴尬（与 low 相反的证据）。这说明 N 并非完全无依据，而是 Memory 中有大量同类冗余描述，但它们属于规则中的弱证据。该问题应由第 1 层（证据能否支持等级）判定，依据判定本身不能发现。

下一步：人工审核 grounding_packet.md 中一部分条目以校准 Judge；逐特质 supported/unsupported 审核需重点检查以"未出现某种行为"为主要依据的结论。

文件：ablations_v2.json（新格式，无 Judge）、ablations_grounded.json（含 judge_grounding 与 judge_reason）、grounding_packet.md、report.md（新旧对照表）、summary.json、replay_audit.json、scripts/replay.py、curate_ground.log。
