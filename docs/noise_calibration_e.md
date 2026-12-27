# 第四轮 PUNet 统一系数 E 对照

本轮检验对三类噪声统一使用一个系数，能否保留按分布标定的去噪效果。令 s 为带噪目录的标称强度。

| 组别 | 初始噪声参数 sigma0 |
|---|---|
| A | s |
| B | k × s，cov 取 k = √(1.18/3)，discrete 和 uniform_ball 取 k = 1/√5 |
| D | min(0.020, max(0.005, s)) |
| E | 所有噪声统一取 s/√5 |

E 仍需知道标称强度。E 不按点云半径调整，也不截断到训练范围。
只有 cov 的 B 和 E 系数不同。discrete 和 uniform_ball 直接引用同一模型、同一场景的 B 组实测值。

## 任务与指标

Teacher10、Teacher4、普通蒸馏 Student4 和本方法 Student4 均覆盖 10K、50K 两种点数和
1%、2%、2.5%、3% 四档强度。每场景 20 个点云。

- 只新增 cov 的 8 个场景 × 4 个模型，共 32 个 E 组任务，640 次整云推理。
- 历史实测任务共 240 个，第二轮提供 96 个，第三轮提供 144 个。加上本轮共 272 个实测任务。
- 全表另有 48 行 D=A 和 64 行 E=B，共 384 行。引用行不计作额外测量。

沿用前两轮的三份权重、patch batch 1、seed 0、单次推理。CD 和双向 P2M 均乘以 10⁴，
按点云等权平均，越低越好。P2M 设定 `min_triangle_area=0.0`。关闭 SOR 和表面投影，
不导出预测点云，不预热、不计时、不测吞吐率或显存峰值。

## 在 Docker 中运行

容器需保留上次的项目环境、三份权重，以及 cov 场景的带噪点云、配对干净点云和网格。
其他两类噪声的数据从第三轮 ZIP 复用。第三轮 ZIP 内含第二轮原包，请勿重新压缩。

如果已通过 Git 同步代码，可直接运行下方实验命令。若使用同步包，请先把
`noise_calibration_e_bundle.zip` 放到容器项目根目录，在该目录执行
`python -m zipfile -e noise_calibration_e_bundle.zip .`。解压会覆盖同名代码文件，并写入第三轮 ZIP 副本。

```bash
cd /workspace
CUDA_VISIBLE_DEVICES=0 python -u tools/benchmark_noise_calibration.py \
  --round4 \
  --punet_root data/ScoreDenoise/PUNet \
  --other_noise_root data/other-noise \
  --device 0 --seed 0
```

运行新实验务必保留 `--round4`，省略它会使用旧协议。可用 `--round4 <第三轮原始ZIP路径>` 指定文件。
省略路径时依次查找项目根目录下的以下文件。

1. `experiments/noise_calibration_abd_20261224_080247_29304.zip`
2. `output/noise_e_input/round3.zip`
3. `noise_calibration_abd_20261224_080247_29304.zip`

原命令末尾追加 `--plan_only` 可核对计划和复用记录，不启动模型。中断后保留原命令参数，
追加 `--resume --output_root <原结果目录>`，目录取首次打印的 `RESULT_ROOT`。

## 结果与复核

汇总核验完成后自动生成 `experiments/noise_calibration_e_<时间>_<进程号>.zip`，终端打印 `ZIP=`。
结果包包含 `round3.zip`、本轮原始记录、计划、源码及配置快照。

| 文件 | 行数 | 内容 |
|---|---:|---|
| cov_e_vs_b.csv | 32 | 仅 cov 的 E 与 B 对照，直接反映改变系数的影响 |
| e_summary.csv | 96 | E 组完整结果，含 64 行 E=B |
| summary.csv | 384 | A/B/D/E 的指标、实际参数和来源 |
| per_cloud.csv | 7680 | 逐云记录及来源 |
| comparison.csv | 96 | 每场景每模型的四组对照 |
| model_comparison.csv | 96 | 每场景每组的四模型对照 |

优先查看 `cov_e_vs_b.csv`。变化率 `E_vs_B_*_change_pct` 为 (E/B − 1) × 100，负值表示 E 更好。
全部 24 个场景中有 16 个场景的 E 与 B 完全相同，汇总时应单独报告 cov 的差异。
如需从已完成的结果目录离线重建表格和 ZIP，可执行
`python -u tools/benchmark_noise_calibration.py --report_only <第四轮结果目录>`。
