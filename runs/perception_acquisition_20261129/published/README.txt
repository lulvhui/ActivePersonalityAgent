结论：已按固定 seed 无标签抽取 10 位 IELTS Train 人物，每人一次完整视频 rollout；complete=9/10。尚无人工作出感知审核，未导出或批准任何 SFT。

API 调用 244，观察 173；Jev=0。失败和 partial 原样保留，不补跑。
Judge 实际设备为 GPU（cuda:0，torch.bfloat16），由沙箱外进程执行；CPU 尝试已被用户中止，旧日志保留，未用于最终判定。
Prescreen 覆盖 9 条 complete、157 条 Memory；209 项：must=29，sample=35，optional=145。
规则 flags={'inferred_motive': 10, 'numeric_measurement': 1}；Judge 不支持=20，类型（仅按 Judge reason 关键词归类）={'transcript_media_alignment': 7, 'source_content_or_asr': 5, 'behavior_or_interpretation_dispute': 6, 'channel_or_prosody_limit': 2}，来源通道={'audio_video': 14, 'text': 3, 'audio': 2, 'video': 1}。逐条 reason 见 report.json，以上都不是人工审核结论。
学生 tokenizer: {'student_model': '/mnt/r6_hdd4t/lhlu/ActivePersonalityAgent/models/Qwen2.5-Omni-3B', 'segments': 244, 'all_roundtrip': True, 'failed_roundtrips': 0, 'max_target_tokens': 2851, 'note': 'Checks generated response text only, including partial/truncated responses. Does not test multimodal expanded positions, training, or optimizer updates.'}

IELTS:13: complete, API=25, observations=17, priorities={'optional': 17, 'sample': 6, 'must': 1}, rule_flags={}, Judge unsupported=1
IELTS:156: partial, API=25, observations=16, priorities={}, rule_flags={}, Judge unsupported=0
IELTS:102: complete, API=16, observations=11, priorities={'sample': 3, 'optional': 8, 'must': 4}, rule_flags={}, Judge unsupported=4
IELTS:56: complete, API=25, observations=18, priorities={'optional': 17, 'must': 4, 'sample': 3}, rule_flags={'inferred_motive': 4}, Judge unsupported=1
IELTS:19: complete, API=15, observations=10, priorities={'optional': 11, 'sample': 3}, rule_flags={}, Judge unsupported=0
IELTS:144: complete, API=27, observations=19, priorities={'must': 2, 'optional': 21, 'sample': 3}, rule_flags={'inferred_motive': 1}, Judge unsupported=1
IELTS:105: complete, API=32, observations=24, priorities={'optional': 22, 'sample': 4, 'must': 5}, rule_flags={'inferred_motive': 1}, Judge unsupported=4
IELTS:66: complete, API=39, observations=31, priorities={'optional': 24, 'sample': 7, 'must': 7}, rule_flags={'inferred_motive': 2, 'numeric_measurement': 1}, Judge unsupported=5
IELTS:14: complete, API=12, observations=7, priorities={'optional': 7, 'sample': 1, 'must': 3}, rule_flags={'inferred_motive': 1}, Judge unsupported=2
IELTS:29: complete, API=28, observations=20, priorities={'optional': 18, 'sample': 5, 'must': 3}, rule_flags={'inferred_motive': 1}, Judge unsupported=2

源版本 0665451598f8659fac11546861da45732cd7cf7f；git diff 4cdc434 HEAD -- amp 仅涉及 amp/cli.py、amp/curation.py 的 Final 筛选，感知流程未变，见 source_diff.patch。
选择规则、排除集合、完整候选集合见 plan.json。视频 task unit 沿用历史实验，为完整 part1 文件，不裁为个别片段。
reviews.json 与 review_packet.md 留给人工，action/reviewer 均未填写。请先审核来源忠实度，不看标签。

archives 保存原始输出（含失败）、API usage 与响应；不含媒体、凭据或权重。index.json/SHA256SUMS 用于完整性校验；解包后按归档中的绝对媒体路径引用主仓库缓存。scripts 提供重现步骤，运行 acquisition 必须使用新输出目录，避免覆盖原始尝试。
测试见 logs/unit_tests.log。当前会话 .git 只读，提交使用独立 Git 元数据 /tmp/apa-0665451-git，工作树 /tmp/apa-0665451。
