# DETR 交通小目标检测 · 新服务器首轮筛选

新机独立完成 G0、G3v、G3o 和 H11 四组训练，训练种子固定为 42。旧机已有种子 41 的队列，继续按原计划运行。两边共用按种子 41 生成的原图清单、预训练权重、更新预算和评测设置。按相同训练种子比较结构差异，再检查不同种子的变化方向。两机硬件与训练种子同时变化，所以不能把差异完全归因于种子。

## 在新服务器启动

在 Linux 单卡环境使用独立目录，从仓库根目录执行。代码分支为 feat/detr-screen30，基于包含 E2 结果的 fe3b11e。训练期间不要切换分支或更新源码。原仓库的 snapshot.pt 不适用于这个实验。

~~~bash
git clone --single-branch -b feat/detr-screen30 https://github.com/gq0722/soda-butr-improvements.git soda-screen30
cd soda-screen30
# 使用已有 CUDA 环境。先前环境为 PyTorch 2.8.0+cu128、torchvision 0.23.0+cu128。
python -m pip install -r requirements.txt requests
bash soda_formal/start.sh check
nohup bash soda_formal/start.sh run >screen42.log 2>&1 </dev/null &
tail -f screen42.log
~~~

若已经克隆且工作区干净，可执行 git fetch origin、git switch feat/detr-screen30、git pull --ff-only 后从安装依赖开始。check 只运行 CPU 回归和清单检查。run 会检查 GPU、下载缺少的文件、校验、执行两个工程检查、依次训练四组并评测。只准备数据和校验可用 bash soda_formal/start.sh prepare。需要支持 BF16 的 NVIDIA GPU、nvidia-smi、Linux 文件锁、可用的 PyTorch 与 torchvision 环境。建议在数据盘留出至少 55 GiB，可用空间不足会停止下载或等待。

默认数据目录是仓库下的 .soda-screen30，首次下载使用 [BUTR-S VisDrone 权重](https://github.com/zhangyi-magic/BUTR/releases/download/checkpoints/butr_s_visdrone.pth) 和 [固定版本的 Images.zip](https://huggingface.co/datasets/VoltaLemon/SODA-D/resolve/2f6ae9d52f9aa989aa9fa995a1cb408000b1da54/Images.zip)。labels.zip 随仓库提供。已有文件可在启动前设置下面的环境变量，仅设置实际需要的项。

~~~bash
export SODA_HOME=/root/autodl-tmp/soda-screen30
export SODA_IMAGES=/path/to/Images.zip
export SODA_WEIGHTS=/path/to/butr_s_visdrone.pth
export CUDA_VISIBLE_DEVICES=0
# Hugging Face 主站不可达时可选
export SODA_HF_ENDPOINT=https://hf-mirror.com
~~~

显式指定的文件必须存在。自动下载支持图像包断点续传，若服务器忽略续传范围则停止并保留部分文件。完整包需为 26,754,343,886 字节，检查 SHA-256、ZIP CRC、24,828 张图片与标签集合、冻结清单和权重哈希。失败时检查 screen42.log 和状态文件，不会把未验证的部分包用于训练。

## 查看进度和同步

~~~bash
work="${SODA_HOME:-$PWD/.soda-screen30}/worker42"
cat "$work/status.json"
tail -n 6 "$work/screen_G0_s42.log"
# 需要停止当前队列时才执行下一行
# touch "$work/STOP"
~~~

同一工作目录有队列锁。需要恢复时确认旧进程已退出，移走自己创建的 STOP，再在相同环境和代码版本运行原启动命令。下载、完整包校验、评测汇总及等待阶段可能延迟响应。每 50 步和每轮结束保存检查点，未保存部分重新计算。启动时跳过已完成组。既有结果与新结果冲突时保留原文件并停止。进程退出后不会自行重启。

每完成一组正式评测，自动生成 screen30_results/seed42/ 下的对应 JSON。只提交指标和配置。先核对变更再推送，避免提交训练权重、日志或图片。建议在四组结束后执行。

~~~bash
git switch -c results/screen30-seed42
git add -- screen30_results/seed42
git diff --cached --stat
git commit -m "Report screen30 seed42 group A metrics"
git push -u origin results/screen30-seed42
~~~

其他机器通过 git fetch origin 和 git show origin/results/screen30-seed42:screen30_results/seed42/H11.json 读取单组结果。种子 41 的旧队列可在本分支的独立工作副本执行 python -m soda_formal.report /path/to/old/work --seed 41 导出至 seed41 子目录。请使用独立的 results/screen30-seed41 分支。无需将服务器登录信息写入 Git。

## 当前协议

筛选不是定型。本次队列只覆盖同一四层检测网络内部的 G0、G3v、G3o、H11。不是原版 D-FINE-S 论文复现，更没有完成跨架构排名。另行核验 YOLO11s、RT-DETRv2-S、原版 D-FINE-S 与 BUTR-S 的实现与预训练条件后再决定主基线。

|阶段|训练原图|开发或确认|每轮切片和优化器更新|运行方式|
|---|---:|---|---|---|
|工程检查|8|4 张，限早期接入检查|仅取完整、截断和空片样例，各一次更新，重载检查点|先 G0、后 H11，不计成绩|
|screen|3,344|fastdev 512 张|72,760 片，循环补 8 片，4,548 次更新|每组 1 轮、训练种子 42，四组串行，跑完停止|
|mid|5,572|fastdev 512 张|121,196 片，补 4 片，7,575 次更新|不自动执行，入口默认 3 轮|
|pool|11,145|confirm726，726 张|242,416 片，15,151 次更新|不自动执行，入口默认 3 轮，非官方测试|

从 12,383 张训练源中留出 1,238 张，余下 11,145 张训练池的 30% 四舍五入为 3,344 张。make_split.py 在 quick20 基础上，按目标密度和是否含极小目标分层，从 mid50 其余原图添加 1,115 张，按标注统计匹配度选择固定清单，不读模型成绩。对原图 ID 去重、集合嵌套、哈希、切片数和训练/开发互斥做硬检查。当前 screen30 有 36,195 个标注框，3,340 个原图极小框。训练块按四张原图组成，块内随机打乱切片，保留自然空片比例；四组共用同一顺序。fastdev 有 11,136 张切片，所有视图先映射回原图再评测。

全量确认前需先检查训练趋势和收敛情况。如果四组都未收敛，使用另外的对齐预算版本接续同一比较，不因单种子一轮的排序淘汰某个模型家族。mid 复验建议同一组 41/42/43 三种子；比较同种子成对差异。pool 的 confirm726 在模型和评测规则冻结前不评测。若这部分已经参与过其他调参，只作为内部复核。正式 12,383 张全训练集重训须另配独立评测；当前队列未启用。

## 结构与对照

- G0：本地 HGNetv2-B0、四层 P2–P5 HybridEncoder、三层 D-FINE 解码器，600 查询，不用去噪。G3v、G3o 与 H11 固定上述路径。
- G3v 与 G3o：尺度头及调制相同，极小阈值为 144 像素²，分别按切片可见面积和原图面积打标签。两者只换标签，检测回归均为可见框。尺度损失系数 0.10。
- H11：G3o 上增加 16 通道局部特征，左右上下四个方向取邻侧 1:2:1 均值与中心之差。由局部特征、高层语义、内部切线距离与四个内部标志输出逐边可信度。仅调制新增残差；β 从 0 开始，卷积投影正常初始化。四边辅助损失系数 0.05，按边与可见性分组。接触切线与截断分开；原图外沿不可知边忽略。同一网格中心冲突只跳过辅助监督。空目标批次不伪造正例。推理只需可观察的切片位置标志，不输入真值尺度或裁剪标签。
- 其余模式 H11v、H10、H01、H00、K1 作为后续结构控制保留，尚未加入正式队列。H11−G3o 只能说明组合效果，需要定向/非定向与加权/不加权的二乘二对照及固定几何控制，才能细分贡献。跨切片排序、学习式合框不在这版。
- 固定 butr_s_visdrone.pth 文件摘要，严格检查匹配张量，仅重新初始化 8 个分类头张量，载入 952 个兼容张量。文件名和哈希用于可复现性，最终论文仍应核实权重原始发布来源。两阶段自动检查均用相同权重文件，正式组从同一初始化重新开始，不复用工程检查成绩或权重。

## 训练和评测

从 Images.zip 按需解码 JPEG，整数坐标裁剪 800×800，步长 650，末片贴边。每个工作进程最多缓存 6 张原图；不再二次编码切片。保留正面积交集，变换时同步保留原图框行号、原始面积和可见边。每张原图只能属于一个集合。训练不做 Mosaic、缩放或重复采样；旧 JPEG 二次编码结果不能作严格结构对照。

正式训练固定每次更新使用连续 16 张切片，按资源切换微批和梯度累积，使用 BF16，冻结 BN 运行统计量。检测、尺度和边缘损失仍按原顺序每两张计算再等权平均，降低空片比例和目标数量对不同微批的影响。数值舍入和随机算子仍可能有差异。AdamW 学习率主干 2e-5、其他 2e-4，前 250 次线性预热，后恒定，梯度范数上限 1。每 50 步及轮末原子替换 last.pt，保存模型、优化器、Torch CPU/GPU 随机状态和更新编号。数据顺序由 seed 与轮次确定，恢复时跳过已保存批次，非完全逐位确定性保证。资源退出时未保存进度会重做。以最后一步权重评测，不按指标挑选最优轮次。

固定 A 组：每个查询取最高分的类别，分数至少 0.02；坐标还原后按类 NMS，IoU 0.5，每类最多 100 个。输出 predictions_A.json、done.json 与逐类 AP；本地 COCO AP、AP50、AP75、APeS 使用转换标签，不含官方 ignore 区，非官方测试成绩。工程检查的 done.json 不记录 AP。训练时长看日志 seconds_per_update，首步包含预热，不用此前合成数据速度承诺完成时间。

## 动态批量和资源保护

启动时要求连续 6 次采样空闲显存至少 12,032 MiB，平均利用率不超过 50%，其中达到 85% 的最多 1 次，最后一次低于 75%。默认要求单卡空闲，检测到其他 GPU 进程会让行。独占时从微批 2、累积 8 次起步，资源稳定后依次尝试 4×4 和 8×2。工程检查固定 2×8，评测固定微批 2。

每约 20 秒在本任务暂停计算后采样利用率。连续 3 次不高于 35% 且本档至少 12 步才允许升档。微批 2、4、8 的分配器上限分别为 5,120、6,656、14,336 MiB，另预留 6 GiB 和 256 MiB 余量。若升档后最近至多 10 步的中位耗时比之前慢超过 5%，且两档各有至少 8 条记录，则退档。该计时包括主动等待，取数据和存盘除外。实际微批和累积见各组日志的 UPDATE 与 BATCH_CHANGE。GPU 利用率达到 90% 连续两次、温度达到 81℃、可用盘不足 24 GiB、容器匿名内存超过配额 90% 且总占用超过 94% 等情况会让行。

退出码 75 表示资源让行，等待 120 秒后重新检查。微批 8 或 4 的显存溢出分别返回 84 或 82，等待 60 秒后降低当前组上限并重新检查资源。微批 2 显存溢出（76）、校验失败或非有限值等硬错误会停止。四组完成时写入 SCREEN_DONE_REVIEW_REQUIRED，之后不自动启动更大规模训练。
