# 一次启动种子 42 的连续训练

[查看逐轮记录](../aligned30_results/seed42/BATCH.md)　·　[查看原实验协议](README.md)

## 新服务器首次启动

从完成 ee26510 那批实验的原工作目录执行。继续用原 Python 环境、同一张可用 GPU 和同一数据盘。若原来单独指定过 SODA_HOME、SODA_IMAGES、SODA_WEIGHTS、SODA_YOLO_WEIGHTS 或 CUDA_VISIBLE_DEVICES，请沿用原设置。权重和图像路径用绝对路径。训练状态文件保存在服务器本地，GitHub 只有摘要，不能凭摘要恢复训练。

~~~bash
set -e
export SODA_HOME="$(realpath "${SODA_HOME:-$PWD/.soda-screen30}")"
test -f "$SODA_HOME/aligned30/seed42/G2/last.pt"
test -f "$SODA_HOME/aligned30/seed42/G0/last.pt"
git fetch origin feat/aligned30-batch
git worktree add -b results/aligned30-batch-seed42 ../soda-batch42 FETCH_HEAD
cd ../soda-batch42
nohup bash aligned30/start.sh batch --push >>batch42.log 2>&1 </dev/null &
echo "batch pid $!"
~~~

启动后检查 batch42.log 中的 RESUME_CHECK、同步状态及第一组 TRAIN。程序会逐组核对已发布的指标、清单、训练参数、旧版代码摘要和服务器本地检查点。若找不到旧文件，先定位原来的 SODA_HOME。不要重头训练来补缺失记录。所用环境和上轮一致，PyTorch 2.8.0+cu128、Ultralytics 8.3.230。

## 单卡执行顺序

|次序|模型|从哪一轮续训|新增模型轮次|
|---|---|---:|---:|
|1|G2、G1、Q300、BG25|1 → 2 → 3|8|
|2|G3m、G3v、H11|1 → 2 → 3|6|
|3|G0、G2、G1、G3o、Q300、BG25、BUTR、Y11、YP2、G3m、G3v、H11|3 → 4 → 5|24|

合计 38 个模型轮次、172,824 次新增参数更新。模型按表内顺序串行，每组先完成相邻的两轮，每轮均做 fastdev512 原图评测。原有五个第 3 轮模型不倒回第 2 轮。保留种子 42、原始训练顺序、每轮 4,548 次更新、固定第 1/3/5 轮主比较。新增第 2/4 轮用于观察趋势，不按验证分数挑选最优轮次。第 5 轮结束后停止 GPU 训练，不自动扩大样本集或运行更多种子。

默认在训练全部结束后使用 CPU，在第 3 轮和第 5 轮各做 10 项配对比较，每项按 512 张原图有放回抽样 1,000 次。比较清单可见进度表。区间只反映开发集图像抽样波动。旧预测文件也留在原服务器，如已删除会记录缺失项，其他任务照常执行。

## 保存、暂停与恢复

- 原训练目录下的 last.pt 与 config.json 保持原样。新增状态保存在 $SODA_HOME/aligned30/seed42/模型名/checkpoints-v2/。每 50 个优化器更新以及轮末原子更新 last.pt，包含模型、优化器、更新编号和 Torch 随机状态。完整轮次会另存 epoch-02.pt 等文件。每份轮末权重优先通过硬链接保存，写入下一份 last.pt 时原子替换，避免覆盖历史权重。不支持硬链接时复制并核对摘要。
- 评测前就保存轮末检查点。评测被打断时重启可复用该轮权重，仅重做未完成的评测。last.pt 缺失时回到最近的完整快照。检测到损坏、来源不明、配置或步数不符时跳过相应模型并记录问题。程序不会自动删除检查点来腾出空间，需保证数据盘留有原有 24 GiB 保护空间以及新增快照、预测和日志所需容量。
- 队列沿用 worker42 的互斥锁、GPU 资源检查、显存降档和资源等待策略。单模型硬错误会跳过该模型的后续轮次，其他模型继续。共用数据、环境、锁或代码一致性错误可能阻塞整个队列。队列日志和每个模型的 train.log 留在本机。
- 平稳暂停可创建 $SODA_HOME/aligned30/DRAIN，当前轮评测或当前统计结束后不再调度。需要尽快让行可创建 $SODA_HOME/worker42/STOP，这个标志也会影响同数据盘的其他种子 42 队列。暂停后确认进程已经退出，并移走自己设置的标志。重启时在同一工作树、同一环境重新执行 nohup 启动行。没有创建开机自启服务。
- 已完成记录会自动跳过，避免重复训练。失败修复后执行原启动行即可续跑。每轮末的 done.json 和 predictions_A.json 位于对应模型的 e2、e3、e4 或 e5 子目录。检查中断时最多需要重新计算最近未保存的 50 次更新。

## 自动回传

使用 --push 时只允许在独立结果分支 results/aligned30-batch-seed42 向 gq0722/soda-butr-improvements 推送。启动检查通过后首次同步，每个新轮次评测完成后同步一次，配对统计按轮次同步。仅提交指定的指标 JSON、进度表、比较表和离线 HTML，不上传模型、日志、逐图预测或服务器路径。正常推送失败时本地训练继续，下次同步会重试，不强推。若分支冲突，应先核对两端提交。

~~~bash
tail -n 10 batch42.log
cat "$SODA_HOME/aligned30/status.json"
cat "$SODA_HOME/aligned30/batch-progress.json"
tail -n 5 "$SODA_HOME/aligned30/seed42/G2/train.log"
~~~

最后状态为 BATCH_DONE 时核对完成数量。PARTIAL 表示训练、配对或同步存在缺项，检查 batch-errors.json 和 batch42.log。BLOCKED 表示全局条件不满足。DRAINED 或 STOPPED 表示已响应暂停。队列结束后如仅需重试推送，可使用 bash aligned30/start.sh batch --sync-only。省略 --push 时只保存本地结果。仅查看执行顺序可用 python -B -m aligned30.batch --plan。
