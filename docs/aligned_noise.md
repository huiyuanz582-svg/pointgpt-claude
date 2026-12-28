# PUNet 自建等强度噪声测试集与四模型评估

入口为 `tools/benchmark_aligned_noise.py`。固定原始 clean 点云和网格，独立生成带噪点云。
全部 24 个场景通过落盘复核后，程序才读取三份权重并开始 96 个评估任务。
无需第三方 noisy 文件、任何旧实验 ZIP 或旧标定参数。程序不训练、不改写权重和原数据。

## 容器运行

使用排查分支 `codex/paper2-noise-strength-audit` 的 `c193077` 版本及本次新增文件。
如果通过代码包同步，在 `/workspace` 放好 `punet_aligned_noise_bundle.zip`，
确认本次新增的同名文件没有其他本地修改后执行以下解压命令。已经同步源码时跳过解压。

```bash
cd /workspace
python -m zipfile -e punet_aligned_noise_bundle.zip .
```

在原来的 PointGPT 环境中运行。下面使用容器可见的第一张 GPU，结果名可自行改为未占用的路径。

```bash
cd /workspace
conda activate pointgpt
CUDA_VISIBLE_DEVICES=0 python -u tools/benchmark_aligned_noise.py \
  --punet_root data/ScoreDenoise/PUNet \
  --output_root experiments/punet_aligned_v1
```

省略 `--output_root` 会使用 `experiments/aligned_noise_<时间>_<进程号>`。
请记下开头打印的 `OUTPUT_ROOT=`。首次运行要求结果目录、同名 ZIP 和对应数据目录均不存在。
新数据目录单独保存 480 个 XYZ，约 1,440 万行。评估期间保留该目录，不要并发写入同一结果路径。

### 只生成数据和复核，确认后再跑模型

如希望分开运行，可使用下面这组命令。它与前面的一键运行是两种启动方式，任选一种。
第一条只需 Python 3.8 兼容环境和 NumPy，使用与后续评估相同的 NumPy 版本、数据路径。

```bash
cd /workspace
python -u tools/benchmark_aligned_noise.py --prepare_only \
  --punet_root data/ScoreDenoise/PUNet --output_root experiments/punet_aligned_v1
```

检查终端 `AUDIT=PASS` 及 `experiments/punet_aligned_v1_dataset/strength_summary.csv` 后执行下一条。
同一条命令也用于评估中途退出后的断点续跑。

```bash
CUDA_VISIBLE_DEVICES=0 python -u tools/benchmark_aligned_noise.py --resume \
  --punet_root data/ScoreDenoise/PUNet --output_root experiments/punet_aligned_v1
```

`--resume` 只读重放和复核已有数据，随后校验计划、源码、配置、权重和每个完成任务的原始记录。
不完整任务按模型和场景整项重跑。指定过自定义路径和设备时要保留这些参数。
在已有数据上只做复核可用 `--prepare_only --resume`。
生成阶段中断、质检未通过或数据已损坏时，保留现场检查 `manifest.json` 中的错误和已有 CSV。
解决原因后使用新的输出名，避免覆盖旧文件。不要更换种子或按照模型结果调节容差。

### 输入

`--punet_root` 指向含有下列子目录的 PUNet 根目录。
每个分辨率需要 20 个有限的三列 XYZ，文件名与对应 OFF 一致。

- `pointclouds/test/10000_poisson/*.xyz`
- `pointclouds/test/50000_poisson/*.xyz`
- `meshes/test/*.off`

三份权重的默认路径相对项目根目录。可用下列参数更改挂载位置，仍校验原始 SHA-256 和模型身份。

| 参数 | 模型 | 默认文件 |
|---|---|---|
| `--teacher_ckpt` | 教师 epoch 95，执行 10 步和前 4 步 | `experiments/L_consistency_plus/ckpt-best.pth` |
| `--vanilla_ckpt` | 普通蒸馏 epoch 6 | `experiments/input_ablation/stage2/basic_10to4_seed0_20261118_084517_40/train/ckpt-best.pth` |
| `--method_ckpt` | 本方法 epoch 1 | `experiments/input_ablation/stage2/mixed_10to4_local_endpoint_finetune_1epoch_seed0_20261118_035447_40/train/ckpt-best.pth` |

## 生成与复核协议

三种分布 × 10k、50k × 1%、2%、2.5%、3%，每个场景使用 20 个形状，保留 `0.025`。
每个形状按 clean 包围盒中点和离该点最远的 clean 点确定中心和半径 R。
噪声 ε 在归一化坐标下生成，世界坐标写为 clean + R·ε，保持文件名和点序。
按实际加载流程读取 FP32 坐标，以同一 clean 中心和 R 归一化 noisy 与 clean，再计算配对差值 Δ。
采用去均值总体协方差，分母为点数 N。强度定义为 σ_eff = √(trace(Cov(Δ))/3)。

令 s 为标称值，三类分布的理论协方差迹均为 3s²。对齐量是等效单轴标准差。
单个点的移动距离、方向及分布形状仍有差异。

| 分布 | 归一化坐标下的定义 |
|---|---|
| cov | 自定义各向异性零均值高斯，世界 X 为主轴，C = diag(1, 0.09, 0.09)，协方差为 3s²C / trace(C)。旧第三方生成脚本和主轴方向未核实。 |
| discrete | 0.4 概率静止，±X、±Y、±Z 六个方向各 0.1 概率移动 √5·s。每轴二阶矩为 0.2 × 5s²。 |
| uniform_ball | 单位球面均匀方向，半径 √5·s·U^(1/3)，U 均匀分布于 [0,1)，球内体积均匀。 |

全局种子 0，按协议版本、分布、点数、档位、形状派生 PCG64 子种子。
每云只抽样一次，不对样本重新缩放或筛选。复核使用磁盘回读值，检查哈希、同名配对、点数、点序、
有限性、半径及固定种子重放。逐云 |σ_eff/s − 1| ≤ 5%，场景内等权平均比值相对 1 的偏差 ≤ 1%。
另要求均值向量模长 ≤ 0.1s、协方差各元素按理论标准差乘积归一后的绝对误差 ≤ 0.12、
逐点位移与抽样偏差 ≤ 0.001s。离散质量比例及球内体积分布函数的最大绝对偏差 ≤ 0.03，
并检查离散跳长和球半径。全部阈值预先写入 `protocol.json`。任一场景失败即阻止全部模型启动。

## 质量与效率

- 所有模型在同一场景使用相同文件、相同初始 `sigma0 = TEST_NOISE = s`。实测强度仅用于质检。
  不使用旧实验的倍率、逐云半径修正或训练范围截断。
- 教师步长 0.3，衰减 0.95。两种学生均为 4 步，教师节点 [0, 2, 5, 7, 10]，η = 1。
  FP32、patch batch 1、单次投票、seed 0。关闭 SOR 与表面投影。
- 每场景四个模型连续执行，按场景轮换顺位。每项独立进程串行执行，首云预热 2 次，
  再计时 3 轮，每轮重置随机种子。第 1 轮的真实输出用于质量评估，指标在计时全部完成后计算。
- CD 为 clean 单位球下的 ChamferDistanceL2，P2M 为 mesh 单位球下的双向点面距离，
  显式使用 `min_triangle_area=0.0`。两项只乘一次 10⁴，每云等权，越低越好。
- 计时从 GPU 归一化输入到 GPU 去噪输出，两端 CUDA 同步。含 FPS、KNN、分块、网络和融合，
  排除读写、归一化、外部数据传输、指标计算、种子设置与预热。每项 60 个计时样本，
  报告秒/云、总体标准差、吞吐、PyTorch 分配与保留显存峰值、同场景教师十步耗时除以当前模型耗时的加速比。
- 这些结果只反映自建噪声和固定种子下的表现。测试形状沿用 PUNet，历史训练配置 `VAL_NUM=0`
  曾使用测试形状做验证，解释泛化时应说明这一限制。

## 结果包

完整核验后自动生成 `experiments/punet_aligned_v1.zip`，终端打印 `ZIP=`。
只需回传这个 ZIP。原始数据、权重和新 XYZ 均留在服务器。

| 结果文件 | 内容 |
|---|---|
| `audit/protocol.json`、`audit/manifest.json` | 分布、种子协议、质量门槛、各输入文件和强度表哈希 |
| `audit/strength_per_cloud.csv`、`audit/strength_summary.csv` | 480 条逐云实测与 24 条场景汇总 |
| `README.md`、`summary.json` | 四模型等权均值、运行环境和计数 |
| `comparison.csv`、`summary.csv` | 24 行四模型并列表、96 行逐任务明细 |
| `per_cloud.csv`、`timing_runs.csv` | 1,920 条质量记录与 5,760 条原始计时 |
| `plan.json`、`source/`、`configs/`、各模型目录 | 执行计划、源码配置快照、日志和原始记录 |

保留完整结果目录或将 ZIP 单独解压到新目录后，可离线重建汇总。该命令不需要 GPU、XYZ 和权重，
会更新该目录内的派生表格并新建带 `_report_` 后缀的 ZIP，保留原始 ZIP。

```bash
python -u tools/benchmark_aligned_noise.py --report_only experiments/punet_aligned_v1
```

如需手工运行新增 CPU 合成测试，可在项目根目录执行以下命令。

```bash
python -m unittest discover -s tests -p 'test_aligned_noise*.py'
```
