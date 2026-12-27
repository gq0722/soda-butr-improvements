# 服务器操作说明

**只准备机器时，执行第一、二节就停止。** 第三节才会写正式训练检查点。第四节只读已保存的预测，执行统计并导出。各组含义和先后条件见[实验方案](README.md)。

## 一、从已有仓库新建独立工作树

Linux、Python 3.10 及以上、Bash、一张独占且支持 BF16 的 NVIDIA GPU。先确认没有其他进程需要这张卡。建议沿用上次已跑通的 CUDA 环境，例如 torch 2.7.1+cu128 与匹配的 torchvision 0.22.1+cu128，或 torch 2.8.0+cu128 与 torchvision 0.23.0+cu128。不要在旧实验的工作树内切换分支，也不要混用两套环境做同一对比。

以下命令在已有仓库的根目录执行一次。示例默认数据已放在原仓库的 .soda-screen30 目录。若旧服务器单独配置了数据路径，优先沿用原来的绝对路径。建议将 PILOT_OUT 指向本机 SSD 上的新目录。

~~~bash
set -e
git fetch origin refs/heads/feat/packed-matcher
export SODA_HOME="$(realpath -m "${SODA_HOME:-$PWD/.soda-screen30}")"
export SODA_IMAGES="$(realpath -m "${SODA_IMAGES:-$SODA_HOME/Images.zip}")"
export SODA_WEIGHTS="$(realpath -m "${SODA_WEIGHTS:-$SODA_HOME/butr_s_visdrone.pth}")"
export PILOT_OUT="$(realpath -m "${PILOT_OUT:-$SODA_HOME/pilot30-packed}")"
export CUDA_VISIBLE_DEVICES=0
git worktree add --detach ../soda-packed-matcher FETCH_HEAD
cd ../soda-packed-matcher
git rev-parse HEAD
nvidia-smi
df -h /dev/shm "$SODA_HOME"
ls -lh "$SODA_IMAGES" "$SODA_WEIGHTS" labels.zip
python -c 'import torch,torchvision,pycocotools,scipy; print(torch.__version__,torchvision.__version__,torch.cuda.is_bf16_supported())'
bash pilot/start.sh check
~~~

如已有工作树，进入相同目录并重新设置上面各环境变量即可。缺依赖时先核查 [requirements.txt](../requirements.txt) 与当前环境，保留与驱动匹配的 torch、torchvision。check 在 CPU 使用合成样本和仓库标注检查 14 个模型的初始输出、关键梯度、全量切片清单、同实例配对、断点重载和后处理。无需原图或预训练权重即可单独执行 check。

## 二、只测速并返回资源预算

~~~bash
export M=8
bash pilot/start.sh probe --micro "$M" --workers 4 --steps 24 --through 3
~~~

- probe 先逐字节校验 Images.zip 和预训练权重，再对五组分别执行 3 次预热、24 次计时更新和一段推理。使用真实训练切片，更新只存在于内存，进程结束后丢弃，**不产生正式检查点、不启动正式队列**。测速不能证明精度。
- 汇报 GPU 型号、总显存、空闲显存、CPU 线程、内存和磁盘余量，以及每组的 seconds_per_update、seconds_per_tile、allocated_GiB、reserved_GiB、headroom_ok 和最终 FROM_SCRATCH_HOURS。每轮原始分钟数等于 (4548 × 每步秒数 + 11136 × 单片推理秒数) / 60，另按乘 1.15 加 3 分钟至乘 1.35 加 8 分钟估算快照、评测和抖动。短时样本可能低估拥挤场景开销。首轮结束后，用各组 done.json 的 train_seconds 和 eval_seconds 修正剩余预算。
- 入口只允许一张可见卡，启动时要求空闲显存超过 85%，训练进程的分配器上限为总显存 90%。测速峰值保留显存须低于总量的 80%，已分配显存低于 75%。这几项是本方案的预留规则，不能保证其他进程稍后启动时互不干扰。程序只锁 PILOT_OUT，不抢占、不修改其他任务。
- 任一组 OOM 或余量不足，统一降低 M 后重测。32 GiB 机器可以另测 M=16，只有 5 组均通过且总时间更短时才选 16。已开始训练后不能接着原权重更换 M，新 M 使用全新目录和初始化。若出现文件损坏、共享内存或哈希错误，先修复再开始。
- 预计耗时从零计算，不扣减已完成轮次。没有开跑授权时，返回测速结果即停。

## 三、正式训练及续跑

确认排机窗口后再执行。示例保留约 22 小时的软时间限制，实际值按测速修改。指定 run 后，缺少完全匹配的测速记录会先自动测速，通过才继续。

~~~bash
mkdir -p "$PILOT_OUT"
nohup bash pilot/start.sh run --arms BUTR Guide Scale Fixed Adapt \
  --micro "$M" --workers 4 --steps 24 --seed 42 --through 3 --hours 22 \
  >>"$PILOT_OUT/first-m$M.log" 2>&1 </dev/null &
echo "PID $!"
tail -n 30 "$PILOT_OUT/first-m$M.log"
~~~

逐轮串行跑五组，不并发争卡。每 100 次更新和轮末原子替换 last.pt，每轮单独保存 epoch-01.pt 等不可覆盖快照和 e1/done.json。每一模型的 progress.json 包含耗时、配对行数、最近一次损失和平均查询数。相同命令跳过已完成轮次，缺评测时从该轮快照补评。自定义 hours 是每次进程的软上限，计入校验。更新后和评测开始前检查，已经开始的验证或校验允许结束。硬性回收服务器必须额外留足验证和拷贝时间。

训练出错会退出，不自动改批量或吞掉错误。训练时被强制终止，最多可能重做最近约 100 次更新，评测被中断则重做该次评测。程序核对代码版本、种子、硬件型号、框架版本、数据和实际批量。结果保存在 PILOT_OUT/seed42-m8 一类目录。需要保留该目录的快照及原图预测用于续跑与复核。保存 Torch 的 CPU/CUDA 随机状态，同一协议仍可能受到 CUDA 浮点归约顺序影响。

以下是**按证据选择性执行**的命令。每次只选一条，不能整段排进队列。续到第 5 轮会保留前 3 轮，新增模型从同一预训练点开始。

| 目的 | 单独执行的命令 |
|---|---|
| 复核主对照 | `bash pilot/start.sh run --micro "$M" --arms BUTR Fixed Adapt --through 5` |
| 补语义与尺度交互 | `bash pilot/start.sh run --micro "$M" --arms Blind FixedBlind --through 3` |
| 定位区域先验和反馈贡献 | `bash pilot/start.sh run --micro "$M" --arms Local Back --through 3` |
| 分类与定位 | `bash pilot/start.sh run --micro "$M" --arms Qsame Qsplit --through 3` |
| 跨视图约束 | `bash pilot/start.sh run --micro "$M" --arms Edge Views --through 3` |
| 新种子，从头训练 | `bash pilot/start.sh run --micro "$M" --arms BUTR Fixed Adapt --seed 41 --through 5` |

## 四、统计与交接

首轮全部完成后，保持 PILOT_OUT 和 M 不变。下面的 compare 和 report 不进行模型训练，不需要原图包，仍需本仓库标注与 Python 依赖。

~~~bash
bash pilot/start.sh compare Adapt Fixed --micro "$M" --epoch 3
bash pilot/start.sh compare Adapt BUTR --micro "$M" --epoch 3
bash pilot/start.sh compare Scale Guide --micro "$M" --epoch 3
bash pilot/start.sh compare Fixed Scale --micro "$M" --epoch 3
bash pilot/start.sh compare Guide BUTR --micro "$M" --epoch 3
bash pilot/start.sh report --micro "$M"
~~~

第二阶段补齐 2×2 四格后使用 `bash pilot/start.sh compare --interaction --micro "$M" --epoch 3`。Views 完成后使用 `bash pilot/start.sh compare Views Views --groups L S --micro "$M" --epoch 3`。其他轮次和种子分别指定 --epoch 与 --seed，统计完成后重新执行 report。

report 输出 REPORT.md 和 pilot-seed42-m8.zip 一类的压缩包，只包含各组 done.json、匹配的测速记录、已有配对统计和汇总。工作树不自动提交或上传。回传小压缩包即可复查指标。若走 GitHub 协作，在单独结果分支只提交该包解压后的报告文件。保留预测与权重在服务器，不把数据、令牌、日志和权重加入仓库。
