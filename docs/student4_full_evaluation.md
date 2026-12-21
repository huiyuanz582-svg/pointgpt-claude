# Teacher4 / 普通蒸馏 / 本方法：全SOR关、P2M阈值0.0

入口：`tools/benchmark_student4_full.py`。只做评估，不训练或修改权重。
三模型固定为原始教师直接执行前4步、普通四步蒸馏、本方法四步蒸馏。
教师 eta=0.3、decay=0.95；学生复用 `infer_student`，条件节点 `[0,2,5,7,10]`，
eta=1。默认核对此前已归档的三个冻结权重哈希及学生元数据：

| 标识 | 权重 SHA256 | epoch |
|---|---|---:|
| teacher_4 | b02b7a1acfc8b2345cc33cbb7ff99ddd15ae53042fb94a9a1e722d760b4c730d | 95 |
| student_baseline | 19b09fd485092c02c208dd59eb834f888035c2da231216ebe1895d6230a92403 | 6 |
| student_local_endpoint | 94da5dd125e92bec221bb3a9a72b0896ca48eaef86c05bd057516517950e5a12 | 1 |

## 数据范围

| 数据集 | 质量场景/模型 | 效率场景/模型 | 保存XYZ |
|---|---:|---|---|
| PUNet 高斯 | 8 | 不测 | 50k/3%全部点云 |
| PUNet cov | 8 | 10k/1%、50k/3% | 不保存 |
| PUNet discrete | 8 | 10k/1%、50k/3% | 不保存 |
| PUNet uniform_ball | 8 | 10k/1%、50k/3% | 不保存 |
| PCNet 高斯 | 6 | 不测 | 50k/3%全部点云 |

合计38个场景×3模型=**114个任务/114行质量、18行效率**。两类高斯仅算质量，
不会借用以前的耗时。每个PUNet类别要求10k/50k各4个相同噪声档，PCNet要求各3档。
实际噪声档从目录精确解析，不把第四档固定为2.5%，也不把1.5%等四舍五入成整数标识。
每类均须存在10k/1%、50k/3%。缺失、重复或数量不符直接报错，不部分完成后假称全量。

默认输入：

```text
data/ScoreDenoise/examples/pointclouds/test/PUNet_<点数>_poisson_<噪声>/*.xyz
data/other-noise/PUNet_<点数>_poisson_<噪声>_cov/*.xyz
data/other-noise/discrete/**/PUNet_<点数>_poisson_<噪声>/*.xyz
data/other-noise/uniform_ball/**/PUNet_<点数>_poisson_<噪声>/*.xyz
data/PCNet/noisy/PCNet_<点数>_poisson_<噪声>/*.xyz
```

三个其他噪声支持递归与软链接：根据父目录 `discrete` / `uniform_ball` 或场景后缀
识别类别，cov支持父目录或 `_cov` 后缀。路径中带 lap/laplace/laplacian 的目录排除。
其他未知目录及非10k/50k分辨率会记录为排除项；不会将其冒认为另一类噪声。

PUNet clean/mesh根可为 `data/ScoreDenoise/PUNet` 或 `data/PUNet`；PCNet可为
`data/PCNet` 或 `data/ScoreDenoise/PCNet`。根目录下应有
`pointclouds/test/{10000,50000}_poisson/*.xyz` 和 `meshes/test/*.off`。
逐场景要求clean/noisy名称集合完全一致且每个名称都有mesh，保存全部输入哈希。
云数由完整clean集合确定；此前数据为PUNet各20云、PCNet各10云。

## 指标与XYZ

所有场景强制SOR关闭、表面投影关闭、vote=1。
CD继续使用测试用ChamferDistanceL2，按clean单位球归一化，乘1e4。
P2M继续使用测试用**双向** `point_mesh_face_distance`，按mesh单位球归一化、乘1e4，
本次显式传入 **min_triangle_area=0.0**，同时控制point→face和face→point方向。
不会改成训练用单向P2M，不做epsilon近似或静默回落到默认阈值。

新入口在推理前检查 PyTorch3D 是否支持该参数，在 manifest 记录库版本。
只有新入口给worker传入该阈值，`utils/p2m_loss.py`旧调用保留库默认行为。
旧P2M包采用隐式默认阈值，本次结果必须独立标明0.0，不混入旧协议的P2M对比。
原训练损失和模型权重不修改。

XYZ保存第0轮实际预测，使用与CD/P2M完全相同的输出，还原输入/mesh原始世界坐标，
三列、每行一个点、十位小数，不重跑模型、不再过滤、不覆盖输入点云。
位置为：

```text
RESULT_ROOT/<模型>/<punet_gaussian或pcnet_gaussian>__50000_poisson_0.03/predictions/<云名>.xyz
```

所有模型都保存这两个场景的完整点云；若PUNet20云、PCNet10云，共90个XYZ。
`predictions.csv`列出文件相对路径、点数、坐标系、大小与SHA256。
恢复/汇总会校验完整文件集合和哈希；XYZ缺失或被改动不会作为完成任务跳过。

## 效率（仅三种其他噪声，每种两个场景）

直接复用已验证的 `timed_inference`：GPU上已归一化整云输入到GPU去噪输出，
`perf_counter_ns`墙钟计时、开始和结束均CUDA同步，包含FPS/KNN、分块、全部四步、融合。
排除加载、外层归一化/反归一化、外部H2D/D2H、指标、日志、XYZ及其他文件I/O。

每模型/场景新进程，任务串行、FP32、patch batch=1、8 CPU线程；首张整云预热2次，
完整测试集计时3轮，每轮开始重设seed0，不在每云前重设。指标全部在计时结束后计算。
报告全部云×三轮耗时的秒/云均值±总体标准差 `statistics.pstdev`，
同时保留原始毫秒、逐轮均值、参数量、allocated/reserved显存峰值；峰值取max不相加。
保留原48GiB预算/1GiB余量和OOM失败策略，不自动减batch、减点数或重试。

## Docker内命令

本地修改不会自动同步或提交服务器。用户自行同步本次文件后，在Docker内实际项目根目录执行；
以下使用项目相对路径，对应宿主机 `/home/sapi/zhy/pointgpt-claude`，不假设容器挂载根一定是什么。

```bash
OUT_ROOT="experiments/efficiency/student4_full_p2m0_$(date +%Y%m%d_%H%M%S)_$$"
CUDA_VISIBLE_DEVICES=0 python -u tools/benchmark_student4_full.py \
  --teacher_ckpt experiments/L_consistency_plus/ckpt-best.pth \
  --vanilla_ckpt experiments/input_ablation/stage2/basic_10to4_seed0_20261118_084517_40/train/ckpt-best.pth \
  --method_ckpt experiments/input_ablation/stage2/mixed_10to4_local_endpoint_finetune_1epoch_seed0_20261118_035447_40/train/ckpt-best.pth \
  --data_root data \
  --punet_noisy_root data/ScoreDenoise/examples/pointclouds/test \
  --other_noise_root data/other-noise \
  --pcnet_noisy_root data/PCNet/noisy \
  --p2m_min_triangle_area 0.0 \
  --output_root "$OUT_ROOT" \
  --device 0 --seed 0 --patch_batch 1 --warmup 2 --repeats 3
```

若PUNet高斯实际在别处，只改 `--punet_noisy_root`，应指向包含八个场景的父目录。
clean 和 mesh 沿用上次的根目录自动选择。若有多个候选，附加
`--punet_root data/ScoreDenoise/PUNet --pcnet_root data/PCNet` 并按实际挂载路径调整。
脚本会先打印全部场景、实际目录、云数、是否计时/保存XYZ及所有排除项，再开始评估。
末尾加 `--plan_only` 仅检查目录/配对/哈希，不反序列化checkpoint、不导入模型/CUDA、
不创建结果目录。首次使用新目录；本协议schema4不能接续旧schema1/2/3任务。

中断恢复：保持相同代码、数据、权重和设置，原命令加 `--resume`，并固定
`--output_root` 为上次打印的RESULT_ROOT，不重新生成时间戳。已完整任务校验后跳过，
未完整任务从该模型/场景重跑。

离线从完整记录重建表格/ZIP：

```bash
python tools/benchmark_student4_full.py --report_only /absolute/path/to/RESULT_ROOT
```

## 输出及本地验证

`summary.csv/json/md`为114行质量长表，`comparison.csv`为38行三模型横向表；
`efficiency.csv`为18行效率，非效率场景的耗时/显存为空。
`per_cloud.csv`保留逐云质量；`timing_runs.csv`保留逐云逐轮计时；
`predictions.csv`及各场景predictions目录保留指定XYZ。还有plan、逐任务manifest/log、
代码/配置快照；结束自动生成同名ZIP，包含XYZ，不包含权重/输入点云二进制。

新增CPU fixture在 `tests/test_student4_full_benchmark.py`，覆盖嵌套目录/排除lap、38场景、
114/18行结果、XYZ完整性、0.0阈值显式传递和旧默认兼容。本次按用户限制不执行这些检查。
只做AST语法和差异格式检查，不把静态检查当成功能或服务器运行验证。

PyTorch3D接口参考：
https://pytorch3d.readthedocs.io/en/latest/_modules/pytorch3d/loss/point_mesh_distance.html
