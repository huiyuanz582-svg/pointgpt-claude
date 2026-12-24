# 第三轮 PUNet 噪声参数标定对照

同一个输入点云只改变传给模型的初始噪声参数。令 s 为带噪数据目录的标称强度。

| 组别 | 初始参数 sigma0 | 目的 |
|---|---|---|
| A | s | 沿用标称强度 |
| B | k × s | 按噪声分布换算单轴标准差 |
| D | min(0.020, max(0.005, s)) | 将标称强度限制在训练初始噪声范围 |

cov 取 k = √(1.18/3)，discrete 和 uniform_ball 取 k = 1/√5。
D 直接截断 s，不乘 k。逐云半径只记录供核对，三组都不根据半径修改参数。
2.5% 和 3% 的 D 组分别读取各自的原始点云，实际传入值均为 0.020。

## 任务分配

Teacher10、Teacher4、普通蒸馏 Student4 和本方法 Student4 使用与第二轮相同的三份权重。
每种模型均覆盖三类噪声、10K 和 50K 两种点数、四个强度。每场景 20 个点云。

| 标称强度 | A | B | D | 新任务 |
|---|---|---|---|---:|
| 1% | 复用第二轮 | 复用第二轮 | 引用 A | 0 |
| 2% | 新跑 | 新跑 | 引用 A | 48 |
| 2.5% | 新跑 | 新跑 | 新跑 | 72 |
| 3% | 复用第二轮 | 复用第二轮 | 新跑 | 24 |

共新增 144 个任务、2880 次整云推理。第二轮提供 96 个实测结果，另外 48 行 D 与 A 完全等价。
总计 240 个实测任务，对照表有 288 行。统计独立测量次数时应排除等价行。

沿用第二轮 CD 和双向 P2M，均乘以 10⁴，按点云等权平均，越低越好。
P2M 显式设定 min_triangle_area=0.0。固定 patch batch 1、seed 0、单次推理。
关闭 SOR 和表面投影，不导出预测点云，不预热、不计时、不测吞吐率或显存峰值。

## 在 Docker 中运行

将本轮同步包放到上一轮容器的项目根目录。该包包含修改的代码、说明和原始第二轮结果 ZIP 的副本。
保留容器中已有的数据、权重和其他项目文件。解压会覆盖同名代码文件。

```bash
cd /workspace
python -m zipfile -e noise_calibration_abd_bundle.zip .
CUDA_VISIBLE_DEVICES=0 python -u tools/benchmark_noise_calibration.py \
  --reuse_zip output/noise_abd_input/round2.zip \
  --punet_root data/ScoreDenoise/PUNet \
  --other_noise_root data/other-noise --device 0 --seed 0
```

通过 Git 同步时，可把 `--reuse_zip` 指向原有的
`experiments/noise_calibration_20261223_080955_13022.zip`。该参数选择第三轮，省略它会启动原来的 A/B/C 实验。
脚本核对第二轮原始 ZIP 的 SHA-256、权重、推理配置、输入文件哈希与逐云记录。请保留原始 ZIP 字节，勿重新压缩。
加入 `--plan_only` 可先核对任务、数据和复用记录，不运行模型或创建结果目录。

默认在 `experiments/noise_calibration_abd_<时间>_<进程号>` 下保存结果。记下首次打印的 `RESULT_ROOT`。
中断时在原命令末尾追加 `--resume --output_root <原目录>`，保留 `--reuse_zip` 和其他参数。
已完成的任务会重新核验，未完成的任务从该任务开头重跑。

## 输出与复核

所有记录通过逐云和跨模型一致性检查后，在结果目录旁自动生成同名 ZIP，路径打印为 `ZIP=`。

| 文件 | 行数 | 读法 |
|---|---:|---|
| summary.csv | 288 | 四个模型的 A/B/D 结果及参数范围 |
| per_cloud.csv | 5760 | 逐云标称值、实际值、半径、CD、P2M 和来源 |
| comparison.csv | 96 | 每场景每模型的 A/B/D 对照，含相对 A 的变化和 B 相对 D 的变化 |
| model_comparison.csv | 72 | 每场景每组并排列出四个模型的 CD、P2M 和综合分数 |

`origin` 为 `new`、`round2` 或 `same_as_A`。`source_round`、`source_calibration` 和
`source_condition` 指向实际测量。综合分数为 CD + 0.3 × P2M。
`B_vs_D_*_change_pct` 采用 (B/D − 1) × 100，负值表示 B 更好，分母为零时留空。
1% 和 2% 的 D 与 A 相同，重点比较 2.5% 和 3% 下的 B 与 D。

结果包保留原始第二轮 `round2.zip`、新任务的原始记录、源码和配置快照、计划与汇总。
第二轮的 C 数据只保留在原始 ZIP 中，不进入第三轮表格。汇总完成后可在项目根目录运行
`python -u tools/benchmark_noise_calibration.py --report_only <第三轮结果目录>` 离线重建表格及 ZIP。
