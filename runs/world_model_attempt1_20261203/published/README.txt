尝试 1 · RIIV Part 1 可行性

当前结论
修订后的时间轴门槛通过，13 人可进入模型阶段。当前环境缺少 DashScope 凭据，模型试验尚未运行，无法判定可行性。文本与 Final API 调用均为 0 次。

样本与预算
- 初次核验发现人物 102 第 7 轮同一语句位于录像 84–89 秒，轮次文件标为 123.1–128.5 秒。末轮答案也超出录像时长。在任何 API 调用和实验结果之前修改预登记，排除 102。
- 对其他 14 人逐轮核验 157 轮。所有问答文本和转写答案时间均相符。人物 106 末轮答案标至 268.92 秒，其录像到 268.678005 秒，按修订规则排除。
- 剩余 13 人留出 48 轮，每人 3–4 轮。低压 43 轮、中压 5 轮、高压 0 轮。
- 计划使用 qwen3.8-omni-flash 进行 13 次 Final 调用，使用 qwen3.6-plus 进行至多 397 次文本调用。

复核与运行
核验日期 2026-12-04，分支 feature/bounded-refinement，基线 629cc4ea7585cf259872b2a7e2268fdd5f30b1f2。
report.json 包含初次抽查证据、修订后的逐轮核验和留出设置。从仓库根目录执行下列命令可复核准备阶段。

  source scripts/python_env.sh
  export PYTHONPATH=.
  published=runs/world_model_attempt1_20261203/published
  python "$published/scripts/run_attempt.py" prepare --output "$published"

配置获准的 .env 后，将 prepare 换成 generate；必要时加 --env-file 指定文件。generate 保存调用日志和 rewrite_review_sample.json。检查 10 条样本的原始发现与改写后，将核验记录按相同顺序保存为 rewrite_review.json，每条保留 person_id、turn、rewritten，另记录 topic_or_examiner_leakage 布尔值。发现泄漏时记录 corrected_description，并在检查修订后标记 corrected_description_checked 为 true。最后以 choose 阶段运行对比选择并生成指标。首次 API 之前的 report.json 未含任何实验指标。
