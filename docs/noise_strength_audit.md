# 核对 Student4 评估点云的实际扰动强度

在上次运行四步模型评估的容器项目根目录执行。已有同版本仓库时，只需同步新增的
`tools/audit_noise_strength.py`。脚本复用仓库内原有的三个 CPU 工具模块
`utils/student4_full_benchmark.py`、`utils/teacher4_generalization.py` 和 `utils/denoise_benchmark_report.py`。
只需 Python 和 NumPy，无需 GPU、模型权重、网格或之前的结果 ZIP。脚本不会改变训练配置、
推理参数或点云文件。

## 运行

```bash
python -B -u tools/audit_noise_strength.py \
  --data_root data \
  --punet_noisy_root data/ScoreDenoise/examples/pointclouds/test \
  --other_noise_root data/other-noise \
  --pcnet_noisy_root data/PCNet/noisy
```

默认在 experiments 下新建带时间和进程号的目录及同名 ZIP。自定义时传
`--output_root <新目录>`。只检查场景和文件名配对可在命令末尾加 `--plan_only`，
此时不读取坐标或生成报告。若有同名数据集目录，用
`--punet_root data/ScoreDenoise/PUNet --pcnet_root data/PCNet`
选择各自包含 pointclouds/test 的根目录。

脚本沿用四步评估的 38 场景检查，读取 10k 和 50k 的 PUNet 高斯、cov、discrete、
uniform_ball 各 8 个场景，PCNet 高斯 6 个场景。噪声档位取自目录名，保留 2.5%。
上次 PUNet 每场景 20 云、PCNet 每场景 10 云，共 700 对。重复或缺失场景、文件名集合
不一致、点数或列数错误、非有限坐标、零半径都会导致停止。未要求每个模型重复读取数据。

## 阅读结果

优先查看 summary.csv 中的 status、nominal_pct、sigma_eff_pct 和 sigma_ratio。
按云计算后取场景等权平均，sigma_ratio_std 表示各云比值的总体标准差。
per_cloud.csv 记录每对点云的原始统计、警告及文件 SHA-256。manifest.json 记录
输入目录、文件清单、忽略项和计算口径。ZIP 只包含这三份报告。

按 PairedEvalDataset 的归一化定义，用 clean 包围盒中点到最远 clean 点的距离作为
半径 R。以 float64 读取原始 XYZ，第 i 行的归一化位移为 Δᵢ = (noisyᵢ − cleanᵢ) / R。
不对两云分别缩放，不重排，不用最近邻替代原行对应。

| 字段 | 定义 |
|---|---|
| noise / nominal_pct | 目录中的标称值与百分数，例如 0.03 和 3 |
| sigma_eff / sigma_eff_pct | 位移去均值后，三个坐标轴总体方差的均值开方，及其百分数 |
| sigma_ratio | sigma_eff / noise，与下表的理论比值对照 |
| rms_3d / rms_axis | 未去均值的三维位移均方根，以及该值除以 √3 |
| shift_norm | 平均位移向量的模，区分整体平移和随机扰动 |
| std_x、std_y、std_z | 三个坐标轴的总体标准差 |
| principal_std_min/mid/max | 位移协方差矩阵的三个特征值开方，按升序排列，供判断方向性 |
| p95_ratio | 三维位移长度的 95 分位数除以标称值 |
| zero_fraction / axial_fraction | 近零位移点比例、仅一个坐标分量超过容差的点比例，容差为标称值的 0.1% |
| within_nominal_fraction | 三维位移长度不超过标称值加容差的比例 |

以下是仓库噪声变换定义下的参考值。实际测试文件是否按这些定义生成，仍需结合其来源和实测分布判断。

| 噪声 | reference_ratio | 辅助判断 |
|---|---:|---|
| 各向同性高斯 | 1 | 三轴标准差接近标称值 |
| cov | 留空 | 如位移协方差为 s²C，则理论比值为 √(trace(C)/3) |
| discrete | 1/√5 ≈ 0.4472 | 六个轴向各占 10%，其余 40% 静止 |
| uniform_ball | 1/√5 ≈ 0.4472 | 球内体积均匀采样，几乎无静止点，位移不超过半径 |

例如半径为 3% 的均匀球内噪声，理论有效单轴标准差约 1.342%。此比值只用于检查
不同噪声标签的含义，不能据此直接确定最佳去噪步长。

## 异常处置

点数、文件名一致不能保证点序一致。pairing_ratio 为同序三维 RMS 除以独立随机配对时
的理论 RMS。比值 ≥ 0.5、最大位移超过标称值与有效标准差两者较大值的 8 倍、
平均平移超过标称值的 25%、有效标准差不超过标称值的 0.1% 时均标记 review。
这些是排查用的启发式阈值，无法确认局部错序。标记后整场实测均值留空，
从 per_cloud.csv 的 flags 查找具体云，核对生成代码、原始点序和坐标系。
若原数据经过重新采样或重排，必须先获得真实对应关系才能解释逐点位移。

可选的合成数据单元测试命令为
`python -m unittest discover -s tests -p 'test_noise_strength_audit.py'`。
