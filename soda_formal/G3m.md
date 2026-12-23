# G3m 对照实验

## 要回答的问题

极小目标的增益是否依赖每个位置不同的尺度概率？在原有 G3o 的 P2 特征上，模型为每个网格位置预测极小目标中心概率 q。G3m 将 q 在每张切片内取空间均值并广播给所有位置。仍保留逐位置高层语义引导、局部细节残差、原图真实面积监督和尺度辅助损失。取均值的对象为 softmax 后、已分离检测梯度的概率，不跨图片或通道平均。G3m 从同一预训练权重独立训练，训练和推理均使用均值。

首轮结果来自仓库提交 7450c6e 的 [四组指标](../screen30_results/seed42/)，种子 42，单位为 AP 点。

|模型|AP|AP50|AP75|极小目标 AP|
|---|---:|---:|---:|---:|
|G0|14.00|29.60|11.69|5.49|
|G3v|13.37|27.97|10.98|5.50|
|G3o|13.88|29.02|11.36|6.40|
|H11|13.54|29.53|10.65|6.24|

G3o 相对 G0 的极小目标 AP 增加 0.91，总 AP 降低 0.12。H11 的极小目标 AP 与总 AP 在这一轮均低于 G3o。先检验尺度分支的作用，避免在缺乏对照时继续增加边界模块。

## 实验协议

- 主比较为 G3o − G3m 的极小目标 AP。正值支持保留空间变化的尺度概率，负值则表明平均概率在这次筛选中更好。差异小或不同种子方向不一致时暂不作结论。
- 同时报告 AP、AP50、AP75 和九类 AP，检查是否牺牲总体性能或定位精度。G0 为辅助参照。G3m 保留尺度监督及高层语义引导，无法单独验证辅助损失本身的贡献。均值还会改变权重分布与方差，不能单凭该对照证明空间对齐是唯一原因。
- 固定 screen30 的 3,344 张训练原图、72,760 张切片，循环补齐 8 张。种子 42、有效批量 16、4,548 次更新，最后一次权重评测。使用 fastdev 的 512 张原图和 11,136 张切片，固定 A 组后处理。评测使用转换标签，不含官方忽略区。
- 原训练脚本、模型权重来源、数据清单、路由公式实现、损失和评测器沿用首轮。新入口会改变代码摘要。启动时核对原四组本地完成记录与仓库中配置、指标、PyTorch 版本，导出时分别记录新旧摘要。
- 这是看过首轮结果后安排的探索性实验。1 个种子、1 轮训练不能判定最终主基线。下一步优先在相同条件下复验配对差值，并检查更长训练预算下的结果。

## 在新服务器接续

在跑种子 42 的原仓库目录执行，使用原 Python 环境和原 SODA_HOME、SODA_IMAGES、SODA_WEIGHTS、CUDA_VISIBLE_DEVICES 设置。环境变量若曾仅在单次启动命令中设置，需恢复其值。原工程和本次实验必须指向同一个 worker42。使用独立工作树，无需改动原队列正在读取的源码。

~~~bash
git fetch origin feat/detr-screen30-g3m
git worktree add -b results/screen30-g3m-seed42 ../soda-g3m FETCH_HEAD
export SODA_HOME="$(realpath "${SODA_HOME:-$PWD/.soda-screen30}")"
if [ -n "${SODA_IMAGES:-}" ]; then export SODA_IMAGES="$(realpath "$SODA_IMAGES")"; fi
if [ -n "${SODA_WEIGHTS:-}" ]; then export SODA_WEIGHTS="$(realpath "$SODA_WEIGHTS")"; fi
cd ../soda-g3m
nohup bash soda_formal/start.sh g3m >g3m42.log 2>&1 </dev/null &
tail -f g3m42.log
~~~

g3m 会先等待原队列释放文件锁，再核对本地四组记录。原队列异常退出且缺少完成记录时停止。核对通过后复核数据与权重，运行 G3m 工程检查，再只跑一组正式实验。保留资源监测、降档和断点恢复。若需重启，在同一工作树及同一环境重跑启动行即可。不要用 run 代替 g3m。详细训练日志位于 $SODA_HOME/worker42/screen_G3m_s42.log。

完成状态为 G3M_DONE_REVIEW_REQUIRED。先检查输出，按下列方式只提交两份新结果。G3m_comparison.json 记录 G3o − G3m 和 G0 − G3m 的 AP 点差值。

~~~bash
cat screen30_results/seed42/G3m_comparison.json
git add -- screen30_results/seed42/G3m.json screen30_results/seed42/G3m_comparison.json
git diff --cached --stat
git commit -m "Report matched seed42 G3m spatial scale control"
git push -u origin results/screen30-g3m-seed42
~~~
