结论

RIIV Part 1 上未显示世界模型检验可行。16 人、51 轮。C1 19/51（37.25%），
C2 23/51（45.10%），配对差 +7.84 个百分点，按人整簇 bootstrap 95% CI
[−3.92, +22.00]。预登记要求正差且区间不含 0。随机水平 31.37%。
N 的 48 个可反转轮次中，C1 37.50%、C2 45.83%、C3e 50.00%。反转减
C2 为 +4.17 个百分点，95% CI [−4.35, +14.58]。追问、话题转换、抽象题和
其他分层及逐特质对照见 report.json。

16 次教师 Final 全部正常结束。尝试 1 的 5 次截断触及实验脚本设定的 1,600
个正文 token 上限。本次按 curate-final 设置 8,192 与 medium。详细对照见
final_limits.json。文本实际 455 次，含 215 次有效选择、16 次 HTTP 400 和
34 次结构校验拒绝。总计 471 次。失败请求都计入预算。

抽样与局限

从 131 人抽 30 人，16 人达到门槛。录像时间由唯一答案短语与 Memory、原字幕
核验，不使用 ASR 时间、标签或状态字段。保留了无法唯一映射的 Memory，
其中仍可能有留出轮次信息。仅 5 轮有至少中压的文本信号，抢话信号缺失。
结构化泛化的最终投影中，10 人用已通过上一轮 schema 校验的模型输出进行人工
去细节处理。正式抽查 10 条，引导方式改 1 条、描述改 5 条；另外修订 6 条
同类描述残留。所有修订都在选择前完成。

文件

report.json                  调用计数、逐条件准确率、整簇区间、引导分层、N 反转
sample.json                  抽样池、种子、冻结样本和来源
anchor_summary.json          逐人候选、留出和排除情况
anchors/                     逐轮录像区间、原字幕匹配和 Memory 归属
visual_subtitles.json        补充人工识读的原字幕与录像时间
visual_anchor_spotcheck.json  10 个原字幕锚点的目视核验
calls/                       逐次请求、响应和本地验证状态
final_responses/             教师后端原始响应
prepared.json                初版引导标注、信念情境项和行为描述
sanitized.json               第二次去细节后的描述和信念情境项
projected.json               最终情境投影中通过结构校验的模型输出
review.json                  固定样本的两项人工抽查与修订
additional_leakage_corrections.json、context_manual.txt    其他人工修订
choice_plan.json、choices.json                            实际条件、选项次序和判分
scripts/                     截断诊断、抽样锚定、调用和指标脚本
unit_tests.log               201 项单测，6 项跳过

从仓库根目录运行 scripts/ 内各脚本时，请使用本目录下的完整相对路径。
audit_final_limits.py 和 report.py 可离线重跑。anchor.py 需要 ffmpeg、NumPy、
Tesseract 4 English 数据及共享库。experiment.py 的各阶段使用逐次日志，
选择入口要求存在完成的抽查记录。实验设计和运行细节见
docs/world_model_integration.md 第 7 节尝试 2。
