## 当前任务 · 交通小目标检测的三个结构对照

本分支使用 [结构实验启动与回传说明](structure30/README.md)。原 4090 上执行 `bash structure30/launch.sh`，按统一分组重新训练 BUTR-S 和三个结构模块，分阶段回传双种子、同权重干预与 5,017 张验证图的对照结果。旧任务在各自提交和工作树中保留。

## 前序任务 · 双种子复验与三次回传

[查看本次启动、续跑和回传约定](replication/README.md)。本分支使用 `bash replication/launch.sh`。以已完成的 scale-choice30 种子 42 作为只读来源，先补配对、做冻结对照，再从相同预训练起点重新跑种子 41 和 43。主线到 e5 即停，额外 CenterGate 独立。旧实验继续使用各自原提交。

## 可选加速 · 相同微批量下预取下一批切片

在独立的 `feat/scale-choice30-prefetch` 工作树使用 [fast 操作说明](choice/README.md)。沿用 502fcce 的 OUT，待旧进程安全退出后才测速，依据实测选择加载方式。原 `all` 命令仍然可用。

## 前序任务 · 四组尺度选择正式训练

见 [四组训练与回传](choice/README.md)。在 `feat/scale-choice30` 独立工作树运行 `bash choice/start.sh all --diag "$DIAG" --pilot "$OLD" --out "$OUT" --push`。先读 e5 诊断缓存完成配对，再检查、测速、按轮次跑四组至 e5、统计与回传。旧训练和诊断代码保持原样。

## 前序任务 · Adapt 第 5 轮免训练诊断

在 `feat/packed-e5-diagnostics` 分支使用 [诊断操作说明](diagnose/README.md)。运行 `bash diagnose/start.sh check` 检查环境和合成样本。用 `bash diagnose/start.sh run --source /原实验绝对路径/seed42-m8` 启动六组推理。仅评估冻结权重，保留原训练工作树与 e5 断点。不要使用下方历史训练入口启动本任务。

## 前序工作 · BUTR 与 G1 的训练匹配优化

[优化内容、回放数据与回归检查](matcher_checks/README.md)。原训练分支为 `feat/packed-matcher`，新实验请使用独立的结果目录。原实验继续使用原代码和断点。

## BUTR 尺度感知与语义引导结构实验

[分阶段方案与资源估算](pilot/README.md) · [服务器拉取、测速和断点续跑](pilot/SERVER.md)

原训练实验使用 `bash pilot/start.sh check` 做合成样本检查，`bash pilot/start.sh probe` 单独测速。明确选择 `run` 后才正式训练。首轮在固定 30% 训练池上比较 BUTR、Guide、Scale、Fixed、Adapt，默认每组 3 轮。

## 以前的 BUTR 全量对照实验

[独占单卡启动与 35 小时预算说明](full35/README.md)

历史全量实验的入口为 full35/start.sh。BUTR 和融合结构使用全部 12,383 张训练图、独立的 5,017 张验证图。两组按同一预算交替训练。结果分支为 results/butr-full35-seed42，原 30% 实验独立保留。

## 种子 42 连续训练

[新服务器启动说明](aligned30/BATCH.md) · [逐轮进度及同轮差值](aligned30_results/seed42/BATCH.md)。按原协议续跑 12 组，保留每轮权重和指标，统一比较第 3 和第 5 轮。

## 固定 30% 基线对照与单项消融

[统一实验说明](aligned30/README.md) · [当前结果及逐项差值](aligned30_results/seed42/e1/README.md)。本分支优先运行 bash aligned30/start.sh first，同一数据盘下自动等待先前队列并复用已完成记录。以下为此前的独立实验。

## 追加实验 G3m · 每张切片共享一个尺度权重

[分支说明和启动方法](soda_formal/G3m.md)。在原服务器种子 42 的环境中使用 bash soda_formal/start.sh g3m。只追加一组，沿用首轮训练集、开发集、评测与训练预算。下方 run 命令用于原四组。

## 新服务器 · DETR 30% 结构筛选

[运行与结果回传说明](soda_formal/README.md)。在 feat/detr-screen30 分支使用 bash soda_formal/start.sh run。新机依次运行 G0、G3v、G3o、H11，训练种子 42。旧机继续种子 41。首次启动会下载缺少的数据及权重，已有文件可通过环境变量指定。下文为此前各阶段的实验记录。

# SODA-D 上的 BUTR-S 改进实验

冻结随仓库提供的九类 BUTR-S 中间检查点（第 270,783 次更新），训练局部边界精修头并比较六组整图检测结果。模型代码来源为 [BUTR](https://github.com/zhangyi-magic/BUTR)，对应提交 1b74f1fe4a243b08da53cb928c315cc85a2c1ead，保留上游 LICENSE。

## 新服务器启动

在有 NVIDIA 驱动、Python 3、venv、curl 和 flock 的 Linux 数据盘目录执行。该仓库支持匿名克隆。

~~~bash
git clone https://github.com/gq0722/soda-butr-improvements.git
cd soda-butr-improvements
nohup bash run_soda_improvements.sh > soda_improvements.log 2>&1 &
tail -f soda_improvements.log
~~~

启动脚本创建虚拟环境、安装依赖、下载约 25 GiB 的图像并校验 SHA-256。已有同版本 Images.zip 时可通过 SODA_IMAGES 环境变量指定路径。预留额外空间用于环境、逐图预测与日志。每次运行结果写入 runs 下独立的时间戳目录。后续在仓库目录用 git pull --ff-only 更新代码。

## 配置与产物

默认使用 512 张训练原图训练精修头，验证覆盖 5,017 张原图。小样本验证可运行 bash run_soda_improvements.sh --train-images 4 --val-images 2。使用最终九类权重时可加 --checkpoint /path/to/last.pth。A 为原始 NMS，B 为加权框融合，C 为解码前固定查询预算的跨切片重排，D 为按边界分歧选框精修，E 为相同数量的随机选框精修，F 为重排与精修组合。

metrics.json 汇总六组 AP、AP50、AP75、极小目标 AP 和九类 AP。标注采用 SODA-D 转换版，缺少官方忽略区域。已在旧服务器以 4 张训练图、2 张验证图完成 CPU 端到端检查，新机全量 GPU 结果待运行。

## 第二轮 · 真实检测框的全量成对对照

假设：同一个小目标在两个切片里产生不同的边界和置信度。学习哪一条边更可靠后，用修正量和另一视图的置信度重新估计检测质量，可能让 NMS 保留定位更准确的框。第一轮 C 与 A 的 AP 持平，组合 F 也没有提高 AP，因此这轮专门研究已经被检出的重叠区目标。单视图漏检不在该机制的作用范围。

在原实验目录更新后运行。默认固定第 270783 步检查点，遍历全部 12383 张训练原图及其切片，用检测器实际输出与训练标注的匹配监督两个轻量头，再在全部 5017 张验证原图评估。训练只更新新增头。固定输出目录可以在中断后用同一命令恢复，每 32 张训练原图写一次检查点，验证按原图原子落盘。

~~~bash
git pull --ff-only
SODA_OUT="$PWD/runs/paired-full-270783" nohup bash run_soda_improvements.sh --paired-full > paired-full.log 2>&1 &
tail -f paired-full.log
~~~

四组共用预测、配对名单、冻结权重、按类 NMS 及 COCO 评估器。A 使用原始框和置信度；L 仅用配对学习的四边偏移；Q 仅校准置信度；LQ 把修正后的几何信息送入同一个质量头。仅对同类、中心均处于共同视野、互为最佳匹配的候选进行处理。定位头使用真实正样本的标注边界；质量头同时接受正、负匹配样本，拟合跨 IoU 阈值的通过比例。分类别 AP 列表顺序见 metrics.json 的 classes。

先验证 A 与第一轮的 20.20 AP 可复现。若 LQ 的 AP 与 AP75 没有同时优于 A，或极小目标 AP 明显退化，不作有效改进结论。另比较 LQ 对 L、Q 的差值，报告 LQ − L − Q + A 的交互项（单位为 AP 点）。正交互本身不足以证明比基线好。也要结合重叠区域覆盖率、推理成本与按原图配对的不确定性分析再作研究结论。每图预测供复核；单次运行不构成统计显著性证据。本方案不使用测试标注调参，验证使用转换标注，缺少官方 ignore regions。

## A/L 配对 bootstrap

在完成 paired-full 的服务器仓库目录执行。脚本使用 CPU，读取该次实验的逐图预测、Images.zip 中的图片尺寸和 labels.zip 中的验证标注。先复算 A、L 的四项点估计并与 metrics.json 逐项核对；通过后按原图有放回抽样，同一次抽样对两组使用相同图像与重复次数。默认 1,000 次，种子 41。

~~~bash
venv/bin/python -u bootstrap_al.py --run runs/paired-full-270783
~~~

如原图包位于其他数据卷，追加参数 --images /path/to/Images.zip。结果写入实验目录下的 bootstrap_AL.json，报告 L 减 A 的 AP、AP50、AP75 和极小目标 AP 差值及逐指标 95% 百分位区间。区间描述固定检查点在验证图像抽样中的波动，多训练种子之间的波动需单独验证。

## 第三轮：跨切片定位的收益来自哪里？

第二轮同一 checkpoint 上，L 相对 A 提升 0.091 AP，极小目标提升 0.143 AP。原图配对 bootstrap 的 95% 区间分别为 [0.046, 0.125] 和 [0.050, 0.210] 个百分点。这衡量验证图抽样波动，训练种子和 checkpoint 的影响仍待验证。当前使用转换版 SODA-D 标签，缺少官方 ignore regions，论文表格需注明此口径。

### 第一阶段 · 已提供运行入口

在完成第二轮的服务器仓库执行。需要保留原运行目录的 pair_heads.pt、paired_config.json、metrics.json，以及同一检测器 snapshot.pt。若只有 Git 克隆，可以先以相同权重和 seed 执行第二轮全量命令生成定位头。

```bash
git pull --ff-only
SODA_OUT="$PWD/runs/geometry-270783" bash run_soda_improvements.sh --geometry-reference runs/paired-full-270783
for baseline in M V A; do
  venv/bin/python bootstrap_al.py --run runs/geometry-270783 --baseline "$baseline" --images "${SODA_IMAGES:-Images.zip}" || exit 1
done
```

四组共享一次检测、匹配、代表框、原始置信度与 NMS。A 保留代表框。M 对两框的四条边分别取均值。V 在某一视图的预测边距切片内部边界不超过 1 像素、另一视图可见时采用另一条边，其余情况取均值；原图外边界排除，拼接出无效框时回退到均值。L 复用第二轮的学习式四边修正。全部覆盖 5,017 张验证原图，A 和 L 须在四项指标上复现第二轮结果，容差为 0.01 个百分点。

主要比较 L−M 的极小目标 AP（原图框面积 ≤144 平方像素）。同时报告 L−V、L−A、总体 AP、AP50、AP75 及图像级配对区间。metrics.json 提供点估计，bootstrap_ML.json 等提供区间。每张预测文件的 diagnostics 记录两视图同时匹配同一同类 GT（各 IoU ≥0.5）的框对，分为 GT 被切片截断和完整可见两组。各组边误差和 IoU 总和除以累计框对数即可得到均值。汇总 paired_es_gt / es_gt 可估计可被该机制直接影响的极小目标比例。该诊断偏向已有两个较好预测的目标，漏检需结合覆盖率解读。

### 第二、三阶段 · 按结果推进

1. 若 L 对 M 的主要指标区间下界大于零，并优于 V，换最终 12 epoch BUTR-S 权重，用该检测器的训练集预测重新训练定位头，再复跑四组。若 V 或 M 持平或更好，优先验证该简单规则。若增益无法复现，停止扩展定位头。
2. 在相同 SODA-D 划分上训练 YOLO11s，对照其自身 A 与入选方法。学习式方案需要用 YOLO11s 的训练输出重新拟合头。固定切片尺寸、步长、评测实现和验证图，分别报告每种检测器的绝对 AP 和方法带来的差值。YOLO 接口与训练属于后续工作。
3. 效率比较采用同一设备、相同 batch、预热及固定原图列表，逐组独立计时，报告从解码图像至最终框的每图延迟及峰值显存。四组联合验证的总耗时不能充当单组部署延迟。

## ??? ? ?????????????

??? V ??? AP ? AP75 ????????????????? 1 ????????????????????????????????????????? BUTR-S ??????????????? NMS????????????????????????????????????

| ? | ???? | ???? |
|---|---|---|
| A | ??????? | ???? |
| M | ?????? | ???????? |
| V | 1 px ?????????????????????? | ??????? |
| V2 / V4 | ? V ????? 2 / 4 px | ??????? |
| S | ???????????????????????????????????? | ???????????? |
| P | V ? 1 px ?????????????????????? | ?????????? |

?????? 5,017 ????? 300 ????????????????????????????????????????? V ? A ?????????????????????????????????

```bash
git pull --ff-only
bash run_geometry_sweep.sh
```

?????? `SODA_PRIOR_GEOMETRY="" SODA_OUT="$PWD/runs/geometry-smoke" bash run_geometry_sweep.sh --val-images 32`??????? BUTR-S ??????????????????????????????

```bash
SODA_PRIOR_GEOMETRY="" SODA_OUT="$PWD/runs/geometry-sweep-final" bash run_geometry_sweep.sh --checkpoint /path/to/last.pth
```

- `metrics.json` ?? AP?AP50?AP75????? AP ??? AP?
- `bootstrap_V_vs_A.json` ?????????? 95% ???300 ???????? `SODA_BOOTSTRAP_SAMPLES=1000` ?????? V ? A ? AP75 ? APeS?????? V ???????????????????????????
- `geometry_diagnostics.json` ???????????????????? IoU ??????????????????????????????????????? IoU ?0.5 ?????????????????
- ??????? SODA-D ??????????????????????? `runs/geometry-sweep-270783`????????? JSON ?????????????

## YOLO11s 跨检测器完整对照

`run_yolo11_soda.sh` 在第二台服务器执行完整的 YOLO11s 实验。它会从 `Images.zip` 和 `labels.zip` 生成 800×800、步长 650 的训练切片，训练 YOLO11s，然后在原图坐标上一次生成 A/M/V/S 四组跨切片结果。

```bash
git pull --ff-only
SODA_YOLO_SEED=41 SODA_YOLO_OUT="$PWD/runs/yolo11s-geometry" bash run_yolo11_soda.sh --epochs 300 --batch 8 --workers 4
```

需要三个种子时依次运行 `SODA_YOLO_SEED=41`、`42`、`43`，训练权重分别保存到 `runs/yolo11s/seed{seed}`，四组指标保存到 `runs/yolo11s-geometry/seed{seed}/metrics.json`。A 是原始代表框，M 是两视图对应边平均，V 是贴近内部切片边界时优先采用另一视图边界，S 是按边界距离连续加权。

先做快速检查可以限制原图数量，确认环境和坐标映射后再跑全量。

```bash
SODA_YOLO_SEED=41 SODA_YOLO_OUT="$PWD/runs/yolo11s-smoke" bash run_yolo11_soda.sh --max-train 8 --max-val 4 --epochs 1 --batch 2 --workers 1
```

本入口使用转换版 SODA-D 标签，缺少官方 ignore regions。论文最终表格需要使用官方标注和官方测试评测程序复核。
