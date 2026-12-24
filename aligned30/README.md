## 续训入口

[按轮留存并自动同步的批量训练](BATCH.md) 使用 bash aligned30/start.sh batch --push，从首轮和第 3 轮的结果接续至第 5 轮。下文是已有对照协议和分阶段入口。当前版本的训练状态新增 checkpoints-v2 子目录，恢复时优先读取该目录，旧版 last.pt 保持原样。

# 统一 30% 训练集 · 交通小目标检测对照协议

[首轮实测表](../aligned30_results/seed42/e1/README.md)　·　[离线交互表](../aligned30_results/seed42/e1/comparison.html)　·　[首轮原始记录](../screen30_results/seed42/)

本轮先解决两个问题。相同数据和更新预算下，哪些基础模型有竞争力？同一家族中，哪个改动真正贡献了极小目标 AP？当前实现针对已有种子 42 训练环境，复用已有成果，不改变正在运行的 G3m。

## 先跑哪几组

|阶段|命令中的计划名|训练组与复用关系|何时停止|
|---|---|---|---|
|1 补齐基线|first|复用 G0 第 1 轮，只新增 Y11、YP2、BUTR 三次训练。若 G3m 已完成则自动导入|每完成一组更新表，四个基线齐后停止|
|2 收敛排查|curves|将 G0、G3o、Y11、YP2、BUTR 从第 1 轮的完整检查点续到第 3 轮，新增 10 个模型轮次|第 3 轮同表比较。若曲线仍在明显变化或排序反转，按相同预算继续第 5 轮|
|3 背景诊断|background|G0 对 Q300、BG25。单因素分开跑，第 1 轮只新增两组|单轮只做方向排查，值得保留的对照补到与基线相同的轮次|
|4 尺度分解|scale|G0、G1、G2、G3o、G3v、G3m。若前序记录齐全，第 1 轮只新增 G1 和 G2|检查辅助监督、调制和标签选择各自的增量|
|5 边界消融|edge|G3o、H00、H10、H01、H11、K1|暂缓。先复验 H11 相对 G3o 能否改善端到端结果|

若任务只允许再跑三组，优先 first。若时间只够一个收敛对照，用 custom 同步延长 G0 与 G3o，不能拿第 3 轮结果对比别人的第 1 轮。以上命令均为显式启动，没有自动转入后续阶段。G3m 的第 1 轮尚未完成时，scale 会因缺少前序记录而停止，先完成原 G3m 队列。

## 固定条件

- 按原图划分，先从 12,383 张训练源中留出 1,238 张开发与确认图，再取剩余 11,145 张训练池的固定 30%，即 [3,344 张原图](../soda_formal/frozen/screen30.txt)。不同训练种子只改变初始化和样本顺序，不重抽训练图。
- 统一使用 [fastdev512](../soda_formal/frozen/fastdev.txt)，共 11,136 张切片、5,554 个目标，极小目标 510 个。极小自行车目标为零，极小 AP 对有有效真值的类别平均。confirm726 保持封存，先前若已参与调参则降为内部复核。历史 5,017 张验证图及 best.pt 分数不加入本表。
- 直接从校验后的同一原图包裁出 800×800，步长 650，末片贴边。保留所有正面积交集，整数原图标注，无重复因子采样、残片过滤、Mosaic 或缩放。每轮 72,760 张切片按相同顺序循环补 8 张，4,548 次更新，有效批量 16。第 1、3、5 轮分别为 4,548、13,644、22,740 步，固定末次权重，绝不跨轮次挑选最优。
- 同一 AdamW 参数组学习率 2e-5 和 2e-4，权重衰减 0.000065，250 步预热后保持不变，梯度裁剪 1，BF16。保留相邻两张图归一化的损失计算。G0 系列采用原自适应微批。两种 YOLO 的新层需要 BN 统计，BUTR 动态预算取批内最大值，这三组的微批固定为 2，累积 8 次。
- 统一复用 [原图评测器](../soda_formal/evaluate.py)，每个候选先取最高分类分数，阈值 0.02。YOLO 直接解码到相同的预测表示，不先做额外切片 NMS。A 组全图分类别 NMS 0.5，每类上限 100，COCO AP、AP50、AP75、面积不超过 144 像素²的 APeS 及九类 AP。转换标注没有官方忽略区域。
- 首轮主指标为总体 AP，专项指标为极小目标 AP。预先同时保留两者与 AP75、分类别退化。若只提高极小 AP，明确报告精度取舍。比较训练预算按相同更新和样本量，附训练耗时与峰值显存；这不等于相同算力消耗或各模型最佳训练配置。

## 模型含义与可归因范围

|配对|唯一主动改变的实验因素|能回答的问题|
|---|---|---|
|Y11、YP2|YOLO11s 的 P3/P4/P5 与 P2/P3/P4 检测层和配套颈部组合|两个模型从同一 yolo11s.pt 仅加载前 17 层，共 288 个张量。排除历史 E2 采样、残片过滤和额外预训练层干扰，仍不能把增量归因于单个 P2 头|
|BUTR、G0|本地 BUTRTransformer 动态查询 250–500 与 DFINETransformer 固定 600|同一四层 HGNetv2-B0、同一 VisDrone 权重和九类头初始化，均关闭去噪训练。只作为本地解码器方案对照，不宣称复现原版 BUTR-S 或 D-FINE-S|
|Q300、G0|每张切片固定 300 与 600 个查询|在全部切片上减半查询，对精度、漏检和速度有何影响。不能由此证明多余查询都位于背景|
|BG25、G0|纯背景样本对的 VFL 分类损失系数 0.25 与 1|不删图、不重采样、不增加正例曝光，评估减弱纯背景监督的影响。该改动也影响梯度量级|
|G1、G0|加入高层语义引导的局部细节残差|细节分支的整体作用|
|G2、G1|增加原图尺度辅助监督，无概率调制|只加监督的增量|
|G3o、G2|加入逐位置尺度概率调制|尺度预测参与特征调制的增量|
|G3o、G3v|原图面积与切片可见面积|改变尺度标签的增量|
|G3o、G3m|逐位置与切片均值尺度概率|空间变化和权重分布的联合影响|
|H11、G3o|增加完整方向边界分支|该分支的净增量。方向、权重的作用需 H00/H10/H01/H11 进一步分解|

跨家族预训练来源、损失函数和 BN 处理存在差异。DETR 冻结 BN 运行统计；两种 YOLO 仅冻结共同预训练区的 BN 统计，后续随机初始化层更新 BN。跨家族只排名训练方案，不能解释为纯网络结构优劣。原版 D-FINE-S、RT-DETRv2-S 尚无本协议下通过验证的接入和分数，后续若要宣称跨家族最优，需另行接入并执行同一协议。

## 新服务器操作

在原种子 42 的环境使用独立工作树。沿用原有数据盘及 SODA_HOME，若之前以单次环境变量指定 SODA_IMAGES、SODA_WEIGHTS 或 GPU，请恢复为原有值并使用绝对路径。不要切换正在训练的仓库。以下步骤在原仓库执行，首次创建工作树即可。

~~~bash
git fetch origin feat/aligned-screen30
git worktree add -b results/aligned30-seed42 ../soda-aligned30 FETCH_HEAD
export SODA_HOME="$(realpath "${SODA_HOME:-$PWD/.soda-screen30}")"
cd ../soda-aligned30
# 建议克隆原 Python 环境或用隔离环境，保留 torch 2.8.0+cu128 及匹配的 torchvision。
# 如缺少 YOLO 依赖，在隔离环境安装，避免改动运行中 G3m 的环境。
python -m pip install ultralytics==8.3.230
python -B -m unittest aligned30.test_study
nohup bash aligned30/start.sh first >first.log 2>&1 </dev/null &
tail -f first.log
~~~

Y11/YP2 默认在 SODA_HOME 下读取或下载 yolo11s.pt，也可设置 SODA_YOLO_WEIGHTS 绝对文件路径。只接受与本地验证一致的 SHA-256。G0 与 BUTR 系列使用原 butr_s_visdrone.pth。先核对完整图像包和标签摘要，再进入原队列使用的同一把锁保护下的顺序训练。若 G3m 正在运行，先排队。不会退出或修改原队列。新输出位于 SODA_HOME/aligned30，旧记录从 SODA_HOME/worker42 只读导入。

~~~bash
cat "$SODA_HOME/aligned30/status.json"
tail -n 8 "$SODA_HOME/aligned30/seed42/Y11/train.log"
# 基线补齐后分别选择执行，默认不串联
bash aligned30/start.sh curves
bash aligned30/start.sh background
bash aligned30/start.sh scale
# 例：仅延长一对模型到第 3 轮
bash aligned30/start.sh custom --modes G0 G3o --through 3
# 例：独立复验，使用相同清单，组内固定种子
bash aligned30/start.sh custom --modes G0 G3o --seed 43 --through 3
~~~

每 50 次更新和轮末保存 last.pt，训练与评测分开输出。资源中断后自动回到已保存步；队列退出后在相同环境重跑同一命令即可。共用原任务的 worker42/STOP 停止标志与 queue.lock，停止时也会阻止该目录中的其他等待队列。微批 2 显存溢出或配置不符停止。不要清理原始训练目录。已有记录缺失或版本不符时先排查，不能用别的权重代替。种子 41 若已有另一台机器的成果，不要重复跑或混写，先单独核对协议。

## 统计与决策

先看相同种子、相同轮次时的原始配对差值。可用 CPU 读取已经保存的 predictions_A.json，无需重新训练。在新工作树中执行。

~~~bash
python -B -m aligned30.paired G3o G0
python -B -m aligned30.paired G3o G3v
python -B -m aligned30.paired H11 G3o
# Q300 与 BG25 出结果后再执行
python -B -m aligned30.paired Q300 G0
python -B -m aligned30.paired BG25 G0
~~~

先用相同 512 张原图复算两组 AP 与 APeS，若误差达到 0.001 AP 点则中止。每次抽取 512 张原图并对两种模型共用同一组抽样权重，1,000 次有放回抽样，固定原有分数平局顺序。报告差值百分位 95% 区间、缺类剔除后的有效次数，同时输出分数阈值 0.25、IoU 0.5 下的召回和全图平均误检数。不能将图像抽样区间理解为跨种子稳定性。不同架构的分数校准可能不同，固定阈值只用于诊断。

先看第 1 与第 3 轮的方向，出现排序变化时保留双方并同预算延长到第 5 轮。单次差值或区间跨零时不声称稳定提点。对保留下来的结构固定同一训练配方，至少再取得两个配对种子的结果，同时报告每个种子差值、均值与标准差。最后在未用于调参的数据上确认。禁止把多组单项增量直接相加预测组合收益。

## 回传

每个种子和轮次单独生成 [结果目录](../aligned30_results)，只有配置校验通过的组合才能写入对比表。下载 comparison.html 可交互选择两个模型查看每个类别的增减。每完成一个阶段就回传，训练输出、权重、原图预测和凭据不提交。

~~~bash
git add -- aligned30_results/seed42
git diff --cached --stat
git commit -m "Report aligned screen30 baselines and paired deltas for seed42"
git push -u origin results/aligned30-seed42
~~~
