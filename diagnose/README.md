# Adapt e5 冻结权重诊断

本任务只读取原 e5 快照及验证数据，不创建优化器，不训练，不写入原实验目录。训练代码仍为 1eb7253。[参照报告](https://github.com/gq0722/soda-butr-improvements/blob/33b741c35e2d3a2d267dae49b2159d3e57234022/packed30_results/seed42-m8/REPORT.md)在 30% 训练池、fastdev512 上得到 Adapt-A 的 AP 17.379、APeS 8.347。相对 Fixed，AP −0.503、APeS +0.225，两个配对区间都跨零。

**首要判断**是原先的四格宽高平均和以 P3 格心采样是否拖累了检测。另查模型是否真的用到了区域尺度，固定分数下的召回变化能否在相同误检预算下复现。

## 在原 4090 上执行

进入上次运行 e5 使用的 Linux 环境。使用原先的绝对路径设置 PILOT_OUT 和 SODA_IMAGES，PILOT_OUT 是 seed42-m8 的上级目录。若只知道快照位置，用其父目录 Adapt 再上一级作为 --source。脚本需要本机的 e5 文件，GitHub 只有汇总报告。进入已有仓库，在独立目录运行。

~~~bash
set -euo pipefail
: "${PILOT_OUT:?指向原实验目录，里面应有 seed42-m8}"
: "${SODA_IMAGES:?指向原 Images.zip}"
export SODA_IMAGES="$(realpath "$SODA_IMAGES")"
SRC="$(realpath "$PILOT_OUT/seed42-m8")"
test -r "$SRC/Adapt/epoch-05.pt"
test -r "$SRC/Adapt/e5/done.json"
git fetch origin refs/heads/feat/packed-e5-diagnostics
git worktree add --detach ../soda-e5-diagnostics FETCH_HEAD
cd ../soda-e5-diagnostics
git rev-parse HEAD
export CUDA_VISIBLE_DEVICES=0
nvidia-smi
bash diagnose/start.sh check
OUT="$PWD/.soda-screen30/diagnostics-e5"
mkdir -p "$OUT"
nohup bash diagnose/start.sh run --source "$SRC" --out "$OUT" --workers 4 >"$OUT/console.log" 2>&1 </dev/null &
echo "PID $!"
~~~

已有诊断工作树时直接进入该目录，复用原 SRC 和 OUT。查看日志可用 `tail -n 30 "$OUT/console.log"`。确认单卡空闲，无训练进程争用。入口检查 GPU 型号、原 torch 2.8.0+cu128 和 torchvision 0.23.0+cu128、BF16、数据哈希、训练代码指纹、模型配置和第 22,740 步。仅加载模型参数，无需另行下载预训练权重。启动要求至少 12 GiB 空闲显存、输出盘剩余超过 3 GiB，进程显存上限 75%。建议原 4 个加载进程、32 GiB 主机内存及 1 GiB 共享内存。诊断不改变系统资源设置。

**预留 30–60 分钟**。按上次 4090 的约 100 秒/次验证，六遍验证的基础耗时约 10 分钟。另计原图包校验、诊断分组、I/O、CPU 配对统计和导出。具体时间取决于服务器负载与预测数量。

## 冻结协议

所有模式用同一 Adapt 快照，同一 512 张原图、11,136 张切片、实际批量 8、动态查询规则和同样的 BF16 前向。保留分数阈值 0.02、原图 NMS 0.50、每类最多 100 个预测和 S 几何软融合。按下表顺序执行。A 为结构分析的主要口径，S 单独报告。

| 模式 | 读出的宽高 | 采样中心 | 目的 |
|---|---|---|---|
| legacy | 原版四格平均 | P3 格心 | 直接调用旧 Interaction，复现 e5 |
| size | P2 中心概率最高格的宽高 | P3 格心 | 只改尺寸读取 |
| anchor | 与 size 相同 | 同一 P2 格心 | 再改位置，每轴移动 2 像素 |
| fixed12 | 固定 12×12 像素 | P3 格心 | 用同一 Adapt 权重检查动态采样作用 |
| local | 仅局部预测，四格平均 | P3 格心 | 去掉区域贡献 |
| mix10 | 对数宽高按局部 90%、区域 10% 融合后四格平均 | P3 格心 | 检查对固定比例的敏感性 |

size 和 anchor 在四格中心最大值并列或为零时回退原有方式。各模式保留同一内外圈比例 0.25 和 0.75，越界掩码与原版相同。fixed12 与独立训练的 Fixed 代表不同实验。候选尺度会改变特征，查询数可能随模型预测变化，逐档切片数见 summary.json。

legacy 先校验本机 e5 汇总与参照记录，再检查本次 A 和 S 的 AP、APeS、AP50、AP75 和九类 AP。任一偏差超过 0.02 个 AP 点即停止。先检查数据、权重、推理顺序与环境，保留 legacy/replay_check.json，禁止为通过检查修改阈值。每种模式写完 complete.json 才计为完成。进程异常后使用同一代码和命令重启，按模式恢复，通过校验的统计缓存一并复用。单个未完成模式从头评测。发现哈希冲突时改用新的空 OUT，保留原始记录。

## 统计与决定

1. 首先比较 size−legacy，再比较 anchor−size。另报 anchor−legacy、legacy−fixed12、local−legacy、mix10−legacy。在原图上配对重采样 1,000 次，复核 COCO AP 与 APeS，输出差值、95% 百分位区间和有效次数。多项比较未做校正，单种子结果只作诊断。
2. 在 IoU 0.5 下用每图 10、20、25 个误检预算比较极小目标召回。根据所有面积的误检选择一个全类别共享的分数阈值，同分预测整组保留或舍弃。极小召回按 COCO 面积 0 至 144 单独计算，记录实际误检数。分数下限以上未达到预算时报告缺失，不外推。若原目录内有 BUTR、Guide、Fixed 的 e5 预测和指标，先复核后加入曲线。缺少某组则列入 missing_optional_curves。
3. 标注只供网络预测完成后的统计。按全部、极小、完整极小、截断极小、同一 P3 格多目标及行人、骑行者、自行车分组。每个重叠切片单独计数，区别于原图 AP。比较最大响应选中标注中心的比例、采样起点落框外比例、读取尺寸误差和区域估计胜率。对数误差按 log₂ 宽高计算。理论最优混合误差由真值到两轴预测区间的距离得到，只是离线下界，不进入检测。
4. 区域系数区分原标注中心与实际读取位置。四格平均时统计四格系数平均，宽高换算与裁剪使它不能等同于对最终像素尺寸的精确贡献。固定尺寸与仅局部模式使用零区域贡献。报告另含新增残差与原 P2 的全局范数之比，供判断分支是否真正影响特征。
5. 若尺寸误差和 APeS 同时改善，且 AP 未明显降低，优先从头验证对应的单一改动。若位置变准但检测无收益，先排查中心选错和密集目标。若仅局部与原版相近、mix10 更差，同时区域估计胜率低且最优混合改善微弱，暂缓训练复杂门控。阈值固定时的召回差异若在相同误检预算下消失，优先检查分数校准。不要把推理替换结果当作重新训练后的结论。

## 导出与回传

只在日志出现 DIAGNOSTICS_E5_DONE 且退出码为 0 后回传。输出目录内 export/REPORT.md、export/summary.json、export/classes.csv 为报告白名单，diagnostics-e5.zip 仅打包这三个文件。模式目录的 predictions_A.json、statistics.json、日志与权重留在服务器。程序不会自行向外部推送。

已获回传授权的服务器可新建独立结果分支 `results/packed-e5-diagnostics-seed42`，只把上述三个文件复制至 `diagnostics_e5_results/seed42-m8/`，逐一 git add 并核验暂存清单。禁止 git add 整个目录、禁止强推和重写原分支。如远端结果分支已存在，先拉取核对。返回结果分支、提交 SHA 和报告摘要。没有 GitHub 写入凭证时保留本地报告包即可。任务到此结束，不启动训练。
