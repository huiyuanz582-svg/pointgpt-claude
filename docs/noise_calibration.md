# 第二轮 PUNet 噪声参数标定对照

在同一批带噪点云上只改变推理初始噪声参数 `sigma0`，检验参数标定对去噪质量的影响。
cov、discrete、uniform_ball 各测 10k 和 50k 两种分辨率下的 1% 和 3%，共 12 个场景。
每场景 20 对同名 clean/noisy XYZ 及对应 OFF 网格。教师 T=10、教师直接截断 T=4、
普通四步蒸馏和本方法四步蒸馏都重新执行 A、B、C 三组，共 144 个任务、2880 次整云推理。

## 参数与指标

令 s 为目录标称强度（0.01 或 0.03）。cov 按主轴标准差比例 1、0.3、0.3 的假设，
取 k = √(1.18/3)。discrete 和 uniform_ball 均取 k = 1/√5。

| 组别 | 推理 sigma0 | 对照目的 |
|---|---|---|
| A | s | 保留原始标称参数 |
| B | k × s | 换算为等效单轴标准差 |
| C | k × s / R | 进一步换算到各点云的归一化坐标 |

R 为 `PairedEvalDataset` 计算的 clean 点云包围盒中心到最远点的距离。
C 依赖已知 clean 尺度，属于受控实验，不能据此声称具备盲去噪能力。三组均不依据实测残差调参。

固定 patch batch 为 1，默认 seed 和 device 均为 0。关闭 SOR 和表面投影，每云只推理一次。
CD 使用 clean 单位球上的 ChamferDistanceL2，P2M 使用 mesh 单位球上的双向
`point_mesh_face_distance`，显式设置 `min_triangle_area=0.0`。两项均乘以 10⁴，
按云等权平均，越低越好。另列已有的综合分数 `score = CD + 0.3 × P2M`。
不训练、不测效率、不导出预测 XYZ。

## Docker 运行

将本地代码包按相对路径同步到上一轮容器项目根目录，保留原权重和数据。
运行需要 `tools/benchmark_noise_calibration.py`、`tools/benchmark_teacher10_six.py`、
`utils/noise_calibration.py` 和 `docs/noise_calibration.md` 这四个文件。
若挂载位置不同，将第一行换成实际路径。

```bash
cd /workspace
CUDA_VISIBLE_DEVICES=0 python -u tools/benchmark_noise_calibration.py \
  --punet_root data/ScoreDenoise/PUNet
```

默认从 `--data_root data` 下的 `data/other-noise` 读取带噪数据，可用 `--other_noise_root` 指定其他位置。
三份权重默认路径见[上一轮评估说明](student4_full_evaluation.md)。两种教师共用同一权重。
可用 `--teacher_ckpt`、`--vanilla_ckpt`、`--method_ckpt` 更换路径，固定 SHA-256 校验仍生效。

- 预查时在命令末尾加 `--plan_only`，只核对场景、路径与哈希，不推理。
- 默认输出到 `experiments/noise_calibration_<时间>_<pid>`，首次可用 `--output_root <新目录>` 指定。
- 中断后保留原参数，使用 `--resume --output_root <原目录>` 续跑。使用首次打印的 RESULT_ROOT。
- 已完成时可用 `python -u tools/benchmark_noise_calibration.py --report_only <原目录>` 重新汇总打包。

## 输出

全部任务核验通过后，自动在结果目录旁生成同名 ZIP，终端打印 `ZIP=` 路径。
`summary.csv` 有 144 行，`per_cloud.csv` 有 2880 行。`comparison.csv` 按场景和模型分为 48 行，
B、C 相对 A 的变化百分数为 (新值/A − 1) × 100，负值表示改善，A 为 0 时留空。
`model_comparison.csv` 按场景和组别分为 36 行，并排展示四个模型。
ZIP 另含 `summary.json`、`plan.json`、源码与配置快照、逐任务日志及明细。
