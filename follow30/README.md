# 交通小目标检测第二轮对照实验

## 在完成 8269706 的机器上启动一次

沿用原 Python 环境、数据盘、原图包和预训练权重。在原来运行 aligned30 批量队列的仓库目录执行。若使用过自定义 SODA_HOME、SODA_IMAGES、SODA_WEIGHTS 或 CUDA_VISIBLE_DEVICES，先恢复当时的绝对路径和设备选择。SODA_HOME 应直接包含 aligned30 和 worker42，不是其中的 seed42 目录。原训练使用 torch 2.8.0+cu128。

~~~bash
set -e
export SODA_HOME="$(realpath "${SODA_HOME:-$PWD/.soda-screen30}")"
test -d "$SODA_HOME/aligned30/seed42"
git fetch origin feat/aligned30-followup
git worktree add -b results/aligned30-followup ../soda-follow30 FETCH_HEAD
cd ../soda-follow30
bash follow30/start.sh --plan
nohup bash follow30/start.sh --push >>follow30.log 2>&1 </dev/null &
echo "PID $!"
~~~

如果第一次启动时找不到原始数据目录，先定位原队列的 aligned30/seed42/G1/e5/predictions_A.json，取 aligned30 的父目录作为 SODA_HOME。不要创建同名空数据盘。若工作树已经建立，回到原来的 soda-follow30 目录，沿用相同环境，仅执行 nohup 启动行。不要重建结果分支、推送权重或改动旧实验。运行期间不要切换代码。

~~~bash
tail -n 16 follow30.log
cat "$SODA_HOME/follow30/status.json"
tail -n 5 "$SODA_HOME/follow30/seed42/G1Q300/train.log"
~~~

日志中的 BOOTSTRAP 表示正在补配对，不占训练 GPU。只有需要重评旧权重时才会在 P0 调用 GPU。P0_COMPLETE 后进入 VERIFY_INPUT 和 TRAIN。初次启动核对 SYNC、P0_COMPLETE、首个训练进程和 UPDATE，之后可持续无人值守运行。

## 固定实验顺序

|阶段|种子|方法与比较|新增训练轮次|
|---|---|---|---:|
|P0|42|补齐原计划 8 项和新增 5 项配对，核对已有 G2 对 G1 区间|0|
|P1|42|G1Q300 对 G1、Q300、G0，并计算双因素交互项|5|
|P2|42|G1Edge 对 G1，验证边缘分支|5|
|P3|42|G1Rank 对 G1 和 G2，区分尺度辅助监督和查询重排|5|
|P4|42|BUTRG1 对 BUTR，检验语义引导向动态查询解码器的迁移|5|
|P5|41、43|每个种子先跑入选组合的直接基线，再跑入选组合，各 5 轮|20|

合计 40 个模型轮次，181,920 次新增优化器更新，串行单卡执行。每轮保留原图评测。最终共有 23 项新统计，包括 P0 的 13 项、P1 到 P4 的 7 个差值和 1 个交互项、P5 的 2 个差值。本队列使用固定的 30% 训练集，独立于另一台机器上的 35 小时全量实验，无 35 小时截止时间。

### P0 数据来源与校验

- 参考结果来自 [8269706](https://github.com/gq0722/soda-butr-improvements/tree/8269706/aligned30_results/seed42/e5)。缺失的 G0、G3o、BUTR 第 5 轮指标从 [123a09e](https://github.com/gq0722/soda-butr-improvements/tree/123a09e/aligned30_results/seed42/e5) 原样复制到 reference/，保留两份历史进度表原状。三组第 4 轮无历史快照，不补造分数。
- 原计划补算 G2、G3o、Q300、BG25、BUTR 分别对 G0，另算 G3o 对 G2、G3o 对 G3m、H11 对 G3o。探索性增加 G1 对 G0、G1 对 BUTR、Q300 对 BUTR、G3m 对 G0、H11 对 G0。已完成的 YP2 对 Y11、G2 对 G1 保留在原分支。
- 使用原始第 5 轮逐图预测。缺失或回放不匹配时尝试用完全匹配的 epoch-05.pt 或 last.pt 重评一次。核对 22,740 次更新、代码和训练配置，绝不使用较低轮次替代或重头训练。恢复的预测写入本次 replay 目录。若无合法预测和权重，或配置出现冲突，记录 BLOCKED，修复后重启。全部 P0 完成才放行新训练。
- 每个模型使用同一批 1,000 个原图频数重采样向量，随机数种子 20261223，缓存每次重算的 AP 与极小目标 AP，按同一抽样序号计算差值。沿用原有并列分数顺序。类别缺失的抽样对相应指标联合剔除，有效比例不得低于 95%。逐模型回放误差须低于 0.001 AP 点。已有 G2 对 G1 的两个区间、差值与有效次数还会被独立复核。所报 95% 区间不代表跨种子稳定性，未作多重比较校正。

### 结构与训练控制

- G1Q300 从 G1 的固定 600 查询改为 300，保留同一套高层语义引导。对 G1 的差值表示减少查询的贡献，对 Q300 的差值表示增加引导的贡献。交互项按 G1Q300 − G1 − Q300 + G0 在同一批重采样上计算。组合优于单项本身不足以证明二者存在正交互。
- G1Edge 只移植 H11 的四向边缘、可见性预测与 0.05 倍可见性损失。将 H11 内的 0.5 + q 固定为 1，去掉逐位置尺度调制。边缘残差从零开始，不引入 G3o 的概率门控。
- G1Rank 保留 G2 的原图尺度辅助损失，权重 0.10。对有效 P2 候选的排序分数增加预测的极小目标概率乘以系数，前 1,000 步把系数从 0 线性增加至 0.65，仅影响选入顺序。固定 600 个查询，检测损失仍接收原分类分数。对 G2 的比较用于隔离重排效应。推理不输入标签。
- BUTRG1 从原 BUTR 初始化，仅加入 G1 的语义引导残差。保留动态 250 至 500 查询与固定微批 2，使解码预算与旧 BUTR 使用相同的样本分组。
- 沿用 [原实验协议](../aligned30/README.md) 的 3,344 张训练原图，72,760 张切片，固定 512 张开发原图、11,136 张评测切片。裁剪尺寸 800，步长 650。相同 VisDrone 初始化、样本顺序、AdamW 与预热，冻结 BN 运行统计，有效批量 16，每轮 4,548 步。固定查询模型可用微批 2、4、8，按相邻两片计算检测损失。保持 A 组转换标签评测，无官方忽略区域。
- 只用第 5 轮末次权重选组合。P1、P2、P3 的直接基线为 G1，P4 的直接基线为 BUTR。优先双指标均不下降且至少一项提高的组合，再按相对直接基线的 AP 差值、极小目标 AP 差值从高到低排序，完全相同时采用 P1 至 P4 顺序。如果均未达标，仍按同一排序选一组进行探索性复验。选择结果与输入摘要写入 state.json，不因后续结果重选。
- 种子 41、43 都独立重训直接基线与选中组合，保持固定划分。单列每个种子差值和两个新种子的平均差值。种子 42 参与筛选，不能当成独立确认。所有比较使用相同开发图，仍需其他数据检验泛化。

## 保存、暂停和回传

- 旧目录只读。新增文件保存在 SODA_HOME/follow30/seed种子/模型名 下。weights/last.pt 每 50 步和轮末原子更新，记录模型、优化器、步数和 Torch 随机状态。每轮在评测前另存 weights/epoch-01.pt 至 epoch-05.pt，优先硬链接，复制时验证内容。e1 至 e5 各存 done.json 和 predictions_A.json。评测被打断后可从该轮权重恢复。
- 沿用同一数据盘的 worker42/queue.lock 和资源检查。预留 24 GiB 磁盘，建议开跑前留 40 GiB 以上。GPU 被占用时等待，显存不足时下调微批。单个候选硬错误会记录并继续能独立完成的其他候选，四组齐备前不做 P5 选择。数据损坏、环境不匹配等共性问题需先排除。
- 平稳暂停可创建 SODA_HOME/follow30/DRAIN，当前评测或统计结束后暂停。需要让出 GPU 可创建 SODA_HOME/worker42/STOP，会影响同盘旧任务。等进程退出、移走自己设置的标志后重新运行原启动行。程序跳过已完成的轮次与配对，不创建开机服务。
- 带 --push 时只向 results/aligned30-followup 推送 follow30_results/README.md 和 summary.json，包含每轮指标、九类 AP、配对区间、固定阈值诊断及筛选记录。权重、预测、重采样缓存、日志与路径均留在服务器。首次启动、P0 完成、每轮评测和阶段结尾都同步，不强推。网络中断时本地保存并在下一次提交重试。最终若为 SYNC_PENDING，可运行 bash follow30/start.sh --sync-only。
- 结束时核对 DONE、completed 40、comparisons 23、synced true 以及远端提交。状态 BLOCKED 时先看 follow30.log 和相应模型的 bootstrap.log 或 train.log。仅检查计划用 bash follow30/start.sh --plan。本地合成样本和临时 Git 回归用 bash follow30/start.sh check。
