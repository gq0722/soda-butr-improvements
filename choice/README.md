# BUTR 四组尺度选择训练与回传

从 [原诊断结果 906e11b](https://github.com/gq0722/soda-butr-improvements/commit/906e11b9184fee4d8d87c37c5f4cea951a4dcfbb) 补算同一 Adapt e5 的 size − fixed12 区间。核验通过后，四个模型从相同预训练来源开始训练。原 e5 权重不作为本轮训练起点。

## 可选的显存预取加速

`feat/scale-choice30-prefetch` 从 502fcce 派生，保留原 all、probe、report 接口，新增 fast。训练仍将 16 张切片分成 8+8 两次前向和反向。fast 用单独的 CUDA 流提前传输下一批图像、边界标记和训练标注，匹配需要的两个 ID 字段留在 CPU。当前批和预取批合计 32 张输入，单批 16 张 800×800 RGB 的 uint8 图像约 29.3 MiB。实际占用还取决于暂存、缓存分配器和模型激活。这不会同时保留 32 张切片的反向传播激活。验证和原四组测速沿用原版加载器。

仅在原 4090 下次空闲且没有同一任务进程时运行，使用相同 DIAG、OLD、OUT 和环境。若已进入最后几轮，优先查看剩余步数。低于 12,000 次更新时建议让原作业直接完成。已经在训练时，先在另一个目录准备代码，不做并发测速。确认看护进程不会重复拉起原任务后，按下文 STOP 约定暂停，检查退出码 75、最近一次 last.pt、progress.json 与显存释放情况。只移除自己为本次切换创建的 STOP。原实验已完成时无需启动 fast。

~~~bash
git fetch origin refs/heads/feat/scale-choice30-prefetch
git worktree add --detach ../soda-choice-prefetch FETCH_HEAD
cd ../soda-choice-prefetch
git rev-parse HEAD
# 确认原作业已安全退出，恢复原绝对路径和环境变量后再启动
nohup bash choice/start.sh fast --diag "$DIAG" --pilot "$OLD" --out "$OUT" --push >>"$OUT/chain.log" 2>&1 </dev/null &
echo "PID $!"
~~~

- fast 只在持有原 OUT 的排他锁、复核原配对统计及回归通过后测速。先核对两批输入和匹配一致性，再在相同切片序列上测 Size 原版→预取、SemGate 预取→原版。每次从相同预训练起点开始，5 步预热、40 步计时。测速不读写正式权重。正式续跑再经原入口核验配置和断点。训练代码指纹保持原值，预取模块单独记录文件指纹以及切换时各组步数。
- 仅当两组都变快、合计每步耗时至少减少 3%、预计节约时间超过预取校验和测速成本加 60 秒、两次预取峰值预留低于总显存 70%、已分配低于 68%、测完至少剩余 3 GiB 时使用预取。剩余步数少、测速不达标或校准时 CUDA 显存不足会使用原版。发现校验异常或正式训练出错时停止排查，不降批量。短时测速不能保证整个训练窗口的速度。
- 日志查 IO_TRIAL 和 IO_DECISION，详见 OUT/seed42-m8/prefetch.json。相同 fast 命令重启复用决定。最终 summary.json 的 input_transfer 记录校准信息。若正式启用预取后需要退回原加载器，先安全停机，在原 OUT 执行原 all 命令，向实验负责人另报切换步数，保留 prefetch.json。正式任务仍以 REMOTE_VERIFIED 和 CHOICE30_E5_DONE 为完成标志。
- 开发测试使用 `python -B -m unittest -v choice.test_prefetch`，包括临界条件、恢复、合成数据的 GPU 输入和首步损失对照。BF16 GPU 上多步反向可能有数值波动，保留原切片顺序和训练配置不保证每步参数逐位相同。

## 在原 Linux 4090 服务器启动一次

在原环境设置绝对路径。DIAG 是包含 size、legacy、fixed12 三个目录的 diagnostics-e5，通常位于上次诊断工作树的 .soda-screen30 下。OLD 是上次 pilot 的 seed42-m8，包含 Adapt/e5、Fixed/e5 等。OUT 是新的专用输出目录，不能放进 DIAG 或 OLD。SODA_IMAGES 指向 Images.zip，SODA_WEIGHTS 指向 butr_s_visdrone.pth。沿用 torch 2.8.0+cu128、torchvision 0.23.0+cu128、Python 3.10 以上及原有依赖。确认 GPU 没有其他计算任务，保留桌面进程。确认 origin 为 gq0722/soda-butr-improvements 且有写权限。

在原仓库目录执行以下命令。首次创建工作树。若已创建则直接进入相同工作树核对提交号，不再创建，恢复同一组绝对路径。

~~~bash
set -euo pipefail
: "${DIAG:?set diagnostics-e5}" "${OLD:?set pilot seed42-m8}" "${OUT:?set dedicated output}"
: "${SODA_IMAGES:?set Images.zip}" "${SODA_WEIGHTS:?set butr_s_visdrone.pth}"
DIAG=$(realpath "$DIAG")
OLD=$(realpath "$OLD")
OUT=$(realpath -m "$OUT")
export SODA_IMAGES="$(realpath "$SODA_IMAGES")"
export SODA_WEIGHTS="$(realpath "$SODA_WEIGHTS")"
git fetch origin refs/heads/feat/scale-choice30
git worktree add --detach ../soda-scale-choice30 FETCH_HEAD
cd ../soda-scale-choice30
git rev-parse HEAD
git status --short
export CUDA_VISIBLE_DEVICES=0
nvidia-smi
mkdir -p "$OUT"
df -h "$OUT" /dev/shm
nohup bash choice/start.sh all --diag "$DIAG" --pilot "$OLD" --out "$OUT" --push >>"$OUT/chain.log" 2>&1 </dev/null &
echo "PID $!"
~~~

用 `tail -n 40 "$OUT/chain.log"` 监控。也可在 tmux 中前台执行下列一条，结束时检查退出码。两种方式选其一。

~~~bash
bash choice/start.sh all --diag "$DIAG" --pilot "$OLD" --out "$OUT" --push
~~~

## 顺序与约束

1. CPU 先读取上一轮三个 statistics.json，核对代码、快照与预测哈希，复核 size − legacy、legacy − fixed12 的差值和 95% 区间。缺少缓存时可按预存预测哈希只读重算。按 1,000 次原图配对序列直接相减，预期有效 AP 1,000 次、APeS 966 次。点差约 +0.01459 和 +0.09920。输出 PRIOR_VERIFIED 与 paired_e5_size_fixed12.json。缺输入或错序则停止，不自动重跑推理。
2. 运行离线测试。原 pilot 代码指纹、数据包、标签、预训练权重、运行环境均需匹配。原机器桌面常驻显存约 3.3 GiB，专用入口要求至少 17 GiB 空闲显存，分配器上限为总显存 75%。至少 1 GiB /dev/shm，首次输出盘要求超过 12 GiB，建议留 20 GiB 以上。建议主机可用内存 32 GiB。程序不负责抢占或停止其他任务。
3. 四组先各做 3 步预热、50 步计时和推理测速。保留数据匹配的成功记录，丢弃测速期间的参数。核查每组 reserved <80%、allocated <75% 及训练时间。任一组失败时停止，不自动减小批量。历史估计四组到 e3 约 9–13 小时，累计到 e5 约 15–21 小时，另留统计及异常时间。以实际测速和 done.json 为准。
4. 固定 screen30 3,344 张原图、72,760 张训练切片，配对排序后补齐到 72,768。fastdev512 评测 512 张、11,136 片，转换标签。800 像素切片、步长 650。种子 42，BF16，实际批量 8，梯度累积 2，有效批量 16，workers 4。沿用 AdamW、预热、动态查询、原损失和已优化的匹配。每组每轮 4,548 次更新，按轮次串行执行 Size → Half → LocalGate → SemGate，共 20 个模型轮，每组 e5 计 22,740 步。e3 后不筛选，自动继续至 e5。每轮测 A 原图 NMS 和 S 跨切片软融合。
5. 最后汇总全部轮次。在 e3、e5 对新四组进行 A 组全部六项两两比较，1,000 次原图配对 bootstrap，输出 AP 和 APeS 及每图误检预算 10、20、25 下的极小召回。若 OLD 的同轮预测和元数据齐全，e5 另比较 SemGate 与 BUTR、Guide、Fixed、Adapt，以及 Size 与 Adapt。缺失旧组在报告中列明，旧数据冲突则停止排查。可省去 --pilot 做不含历史配对的分析。主比较为 e5 SemGate 减 LocalGate 的 APeS，整体 AP 为保护指标。其他比较用于探索。单种子与未校正的多个区间不能证明跨种子稳定性。

## 模型设计

所有组保留原 Adapt 主干、P3 格心、P2 双环八点采样、原区域辅助损失、Guide 和 P5 残差门控。中心分数最高 P2 格提供宽高，最大值并列或为零时退回四格均值。令预测宽度为 w，采样宽度为 12×(w/12)^α，高度同理。两组可学习选择器均用 8 通道上下文、中心分数、前两名分数差和两轴对数宽高，额外增加 2,281 个参数。选择器输入停止梯度，检测损失可通过网格坐标更新 α。

| 组 | α 或上下文来源 | 主要检验 |
|---|---|---|
| Size | 1 | 同格宽高读取 |
| Half | 0.5 | 固定折中 |
| LocalGate | P2 池化至 P5 分辨率 | 学习尺度选择 |
| SemGate | P5 高层特征 | 选择器使用高层语义的增量 |

选择器末层和原始输出投影均为零初始化。首步门控梯度可以为零。第 1、10、100、500 步及各轮末记录梯度和最后一个微批次的采样信息。验证时统计全体有效位置的 α 均值、标准差、接近两端的比例和全图 P2 残差范数比。若 α 长期接近 0.5 且标准差极小，应检查梯度及信号强度。不能只凭整体 AP 推断语义选择已学成。

## 暂停、续跑与结果

- 输出根目录由 --out 指定，默认 CHOICE_OUT 或当前工作树 .soda-screen30/choice30。使用目录锁防止同目录双开。每 100 步和轮末原子保存各组 last.pt，含模型、优化器和 Torch CPU/CUDA 随机状态。每轮保留 epoch-01.pt 至 epoch-05.pt、progress.json、done.json、A/S 预测。保留整个 OUT 以备复核。完成后共 20 份独立轮末快照。
- 暂停可在另一个终端执行 `touch "$OUT/STOP"`。训练会在当前更新后保存，已开始的测速、评测或统计可先结束。退出码 75 表示暂停。确认任务退出后移除本次 STOP 文件，重复同一条 all 命令。硬中断最多重做最近 100 步，轮末缺评测则读取快照补评。若评测文件哈希变化会停下。禁止覆盖旧实验。
- 仅带 --push 时，程序使用临时 Git 索引向 results/scale-choice30-seed42 提交 choice30_results/seed42-m8/ 下的 REPORT.md、summary.json、classes.csv、paired_e5_size_fixed12.json。已有同内容结果时复核后返回，遇不同内容不覆盖。权重、原始预测、抽样缓存、凭证、日志均留在服务器。
- 完成须确认正常退出，日志出现 REMOTE_VERIFIED 和 CHOICE30_E5_DONE verified remote。若 SYNC_PENDING，先保留 OUT/seed42-m8/choice30-seed42-m8.zip。修复已有 Git 授权后使用 report 重试。报告和缓存重算不会启动训练。

## 可单独执行的检查

~~~bash
bash choice/start.sh check
bash choice/start.sh pair --diag "$DIAG" --out "$OUT"
bash choice/start.sh probe --diag "$DIAG" --out "$OUT"
bash choice/start.sh report --diag "$DIAG" --pilot "$OLD" --out "$OUT" --push
~~~

check 在合成样本和本地临时 Git 仓库验证。pair 只补统计。probe 完成统计和测速后停止。report 要求 20 份训练结果完整。正式入口 all 已包含这些阶段。可选的 `python -B -m choice.test_forward` 检查 800×800 合成输入的前向一致性。
