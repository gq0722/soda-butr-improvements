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
