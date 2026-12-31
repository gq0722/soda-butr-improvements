# 4090 复验操作手册与交接约定

从 [9231f38 的四组结果](https://github.com/gq0722/soda-butr-improvements/blob/9231f380cd9aa7ba037f6444638cf12dbc46fb4a/choice30_results/seed42-m8/REPORT.md) 继续。训练流程与新产物单独存放。旧目录只读，禁止覆盖、删改或上传原始数据和权重。本轮主线只到两个新种子 e5，不自动启动 CenterGate。上一轮的预取提速 1.41%，沿用标准加载器。

## 1　启动前定位

在运行上轮的 Linux 环境执行。要求 RTX 4090、torch 2.8.0+cu128、torchvision 0.23.0+cu128、BF16、Python 3.10 以上，沿用原依赖。确保无竞争计算任务，保留桌面进程，单卡空闲显存至少 17 GiB，共享内存至少 1 GiB。主流程新输出盘建议预留 25 GiB 以上，另跑 CenterGate 时建议预留 35 GiB。新任务预计占用 20–24 小时，请按实测更新。

| 变量 | 绝对路径与检查方法 |
|---|---|
| SRC | **上轮 scale-choice30 使用的 OUT 下的 seed42-m8**。应有 export/summary.json、LocalGate/epoch-05.pt、draws_e5_LocalGate.json 和 draws_e5_BUTR.json |
| OUT | 新的独立目录，前后保持不变，不能与 SRC 互相嵌套 |
| SODA_IMAGES | 原 Images.zip |
| SODA_WEIGHTS | 原 butr_s_visdrone.pth |
| OLD_PILOT | 可选。上次 pilot 的 seed42-m8，仅当缺少历史组抽样缓存需要回读预测时设置。不能拿 diagnostics-e5 代替 SRC |

先检查 origin 为 gq0722/soda-butr-improvements、现有 Git 写权限和提交身份。不要向聊天发送密钥或令牌。以下命令默认已从旧日志定位路径并设置好变量。原仓库根目录首次执行。

~~~bash
set -euo pipefail
git fetch origin refs/heads/feat/choice30-replication
git worktree add --detach ../soda-choice-replication FETCH_HEAD
cd ../soda-choice-replication
git rev-parse HEAD
git status --short
export SRC OUT SODA_IMAGES SODA_WEIGHTS
export CUDA_VISIBLE_DEVICES=0
: "${SRC:?}" "${OUT:?}" "${SODA_IMAGES:?}" "${SODA_WEIGHTS:?}"
test -f "$SRC/LocalGate/epoch-05.pt"
test -f "$SRC/export/summary.json"
nvidia-smi
mkdir -p "$OUT"
df -h "$OUT" /dev/shm
nohup bash replication/launch.sh >>"$OUT/chain.log" 2>&1 </dev/null &
echo "PID $!"
~~~

核对 HEAD 与交接提交号一致再启动。若已建工作树，复用目录并核对版本。不要重建或重复运行。launch.sh 依赖 Linux flock，记录启动与退出状态，先执行本地测试，再执行 all --push。第一次测试在临时目录内验证本地 Git 推送，不访问真实结果分支。

## 2　运行阶段

1. 校验 SRC 的 summary.json 及同批 1,000 次抽样缓存。复核 e5 全部 11 组配对，再补 Half、LocalGate 分别与 BUTR、Guide、Fixed、Adapt 的 8 项配对。AP 与 APeS 分别应有 1,000 与 966 次有效抽样。若缺少 draws 文件，尝试从原始 A 组预测重建至新 OUT。仅有 GitHub 的汇总不足以补算。缺失或冲突停下报告，不能放宽校验。
2. 冻结 LocalGate 种子 42 的 e5 权重，先复现 A 和 S 的 AP、AP50、AP75、APeS 与九类 AP。A 组约 18.1641 / 9.2986，任一偏差大于 0.02 AP 点停止，保留 replay/native/replay_check.json。依次比较 native、tile、global、half。tile 将每切片的有效门控取均值，global 使用同一旧验证集上已有均值 0.434005，half 固定为 0.5。均不改变动态宽高。前景统计在完成模型预测后按标注中心收集。历史均值仅供解释，不能拿它当作新种子的训练超参数。
3. 先给 BUTR、Half、LocalGate 各做 3 步预热和 50 步测速，核验余量后先种子 41，再种子 43。两种子实际各 15 个模型轮。均从相同预训练权重开始，每轮顺序为 BUTR、Half、LocalGate，三组取相同训练样本排序。固定 3,344 张训练原图，512 张验证原图，转换标签，800/650 切片，micro 8、累积 2、workers 4、每组每轮 4,548 步，e5 为 22,740 步。不根据中途排名提前淘汰。
4. 主指标为新种子 e5 的 LocalGate − BUTR 的 APeS，AP 作为保护指标。Half − BUTR 的 AP 与 LocalGate − Half 的差值作为辅助对照。按种子单独做原图配对，不把 41、42、43 混在一起计算独立样本数。42 为探索性结果，41、43 是重复训练验证，仍使用同一开发集。下一步再决定是否扩大到独立确认集。
5. 各组每 100 步和轮末更新 last.pt，另存 epoch-01.pt 至 epoch-05.pt。检查每轮 done.json、预测和快照哈希。主线共 30 份轮末快照，6 份 last.pt。保留所有本地权重与预测，以便后续复算和诊断。

## 3　自动推送和人工回执

| 时点 | 必须核验的 GitHub 结果分支 | 相比上阶段增加的内容 |
|---|---|---|
| 旧结果复核、冻结诊断完成 | results/choice30-frozen | 8 项补算、4 种冻结结果、前景 α 分组及同权重配对 |
| 种子 41 到 e5 | results/choice30-replication-seed41 | 三模型逐轮指标、15 份快照摘要、e5 配对、召回与分类别结果 |
| 种子 43 到 e5，主流程结束 | results/choice30-replication | 包含前两阶段、两个新种子的逐轮结果、30 份快照摘要、分种子差值和新种子平均 |
| 仅后续单独启动 center 才产生 | results/choice30-center | CenterGate 与三个参照按 41、43、42 分别配对 |

每个分支只新增 `replication_results/<分支去掉 results/ 后的名称>/` 下 **4 个文件**。

- REPORT.md 包含可读的核心表格、配对差值和区间、同误检预算极小召回、耗时与峰值预留。
- summary.json 包含运行配置、全部口径、旧结果来源、快照和预测的校验摘要、门控统计、分类别极小 AP、逐轮数据及配对数值。
- classes.csv 包含来源、种子、轮次、模型、A/S 口径和九类 AP。
- seed42_pairs.json 包含上轮缺失的 8 项补充配对统计。

禁止推送训练权重、预测 JSON、原图、标签包、抽样矩阵、日志、ZIP、访问令牌和其他无关内容。程序使用临时 Git 索引，提交前核对四个文件，常规 push 后用 ls-remote 比对远端 SHA。已存在且内容一致则复核，内容不同则停止该分支推送，不强推。各阶段独立封装，后续阶段继续训练。

**请在当前聊天中回报**，不向其他人或平台发消息。

- 启动后回报代码 SHA、PID、数据路径核验、空闲显存、输出空间与预计结束时间。完成补算时先发 Half/LocalGate 相对 BUTR 的差值和区间。
- 每个阶段实际推送后发送阶段名、远端完整 SHA、报告链接、四个文件清单、当前进度和下步安排。不要把本地提交或 PACKAGE_READY 当作已经上传。
- 中途如发现异常，说明失败阶段、具体报错、最近可恢复步数和处理动作。不得擅自更换种子、降低批量或删除断点。
- 最终回报 3 个分支的完整 SHA 和报告链接，列出种子 41、43 的三个模型各自的 e5 AP、APeS、AP50、AP75、20 误检预算下的召回和相对 BUTR 的配对区间。说明两种子趋势是否保持、耗时、峰值预留显存、30 份快照及 6 份 last.pt 状态。确认正常退出、无残留任务后停止。

## 4　查看、续跑和仅补传

~~~bash
tail -n 35 "$OUT/chain.log"
cat "$OUT/launch-status.txt"
bash replication/start.sh status --out "$OUT"
git ls-remote --heads origin 'refs/heads/results/choice30-*'
~~~

看到三次 PUSH_VERIFIED、REPLICATION_DONE all verified remote 与启动器 exit=0 才算全程同步。若需要暂停，创建 OUT/STOP，待当前保存或评测结束并确认退出码 75。续跑时只移除自己创建的 STOP，按相同路径重启 launch.sh。已完成的轮次、冻结模式、抽样缓存和已推送的相同结果都能复用。硬中断可能重做最近 100 步或未完成的评测。

SYNC_PENDING 表示远端仍未确认。当前阶段的四份报告和 ZIP 保留在 OUT/deliveries/阶段名/，主流程继续。若最后以 3 退出，训练已经结束，有分支需要补传。持有同一 OUT 锁的主进程退出后再按下式复核并补推，不重新训练。

~~~bash
bash replication/start.sh sync --out "$OUT" --push
bash replication/start.sh status --out "$OUT"
~~~

若没有写入权限，返回每个未推送阶段的 ZIP 路径及 sha256sum 校验值，保留本机全部产物。不要索要聊天中的令牌。若分支已存在且内容不同，先汇报冲突，禁止重写。

## 5　单项入口

单独用 pair 只补统计，frozen 只执行到第一阶段。all 表示主流程，已包含前两项。下面是独立命令示例，不要整段排队。

~~~bash
bash replication/start.sh check
bash replication/start.sh pair --source "$SRC" --out "$OUT"
bash replication/start.sh frozen --source "$SRC" --out "$OUT" --push
bash replication/start.sh all --source "$SRC" --out "$OUT" --push
~~~

额外设计的 CenterGate 将门控上下文从粗网格池化改为最大响应所在 P2 格特征，并列时回退四格均值，参数数目与 LocalGate 相同。不移动采样原点。其作用是检验精细局部特征的价值。它需要约 9–12 小时，**主线结束后不要自动启动**。后续选定该实验才在同一工作树和 OUT 单独执行 `bash replication/start.sh center --source "$SRC" --out "$OUT" --push`。
