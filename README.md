# SODA-D 上的 BUTR-S 改进实验

冻结随仓库提供的九类 BUTR-S 中间检查点（第 270,783 次更新），训练局部边界精修头并比较六组整图检测结果。模型代码来源为 [BUTR](https://github.com/zhangyi-magic/BUTR)，对应提交 1b74f1fe4a243b08da53cb928c315cc85a2c1ead，保留上游 LICENSE。

## 新服务器启动

在有 NVIDIA 驱动、Python 3、venv、curl 和 flock 的 Linux 数据盘目录执行。服务器的 GitHub 身份需要本私有仓库的读取权限。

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
