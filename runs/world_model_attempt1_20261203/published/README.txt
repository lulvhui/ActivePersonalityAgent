尝试 1 · RIIV Part 1 时间轴核验

结论
时间轴不一致，按预登记停止。本次未运行对比选择，无法判定世界模型检验在 RIIV Part 1 上是否可行。
API 调用共 0 次（文本 0 次，Final 0 次）。

核验证据
- 15 名 IELTS Train 人物首、中、末共 45 处问答文本及答案时间与轨迹转写一致。轨迹转写把这些时间标作 unverified_asr。
- 人物 102 的 Part 1 录像时长为 173.011995 秒，轨迹和 ffprobe 一致。轮次文件却将末轮答案标为 174.4–189.3 秒，整段在录像结束之后。
- 第 2、5 轮的独特语句与对应音视频 Memory 的录像窗口重叠。第 7 轮同一语句出现在 84–89 秒的录像窗口，轮次文件标为 123.1–128.5 秒，最小间隔 34.1 秒。第 8、10、11 轮也有确认的错位。

复核
核验日期 2026-12-04，分支 feature/bounded-refinement，基线 629cc4ea7585cf259872b2a7e2268fdd5f30b1f2。
report.json 保存逐人转写抽查和人物 102 的独立录像时间锚点。未产生选择输入、响应或准确率。
从仓库根目录运行
  source scripts/python_env.sh
  python runs/world_model_attempt1_20261203/published/scripts/check_timeline.py --output /tmp/riiv-timeline-report.json
