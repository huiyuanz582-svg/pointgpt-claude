# PUNet 高斯噪声补充消融

在已有六模型分支上运行。用同一份 Teacher10 和已有第一阶段权重，分别训练两个 Student4。两个微调任务彼此独立，原六模型无需重测。

| 方法 | 初始权重 | 局部权重 | 终点权重 | 对照目的 |
|---|---|---:|---:|---|
| B1 | A4 第 6 轮 | 1 | 0 | 与 B2、B3 比较相同起点的微调目标 |
| A0+B3 | A0 第 6 轮 | 1 | 1 | 与 B3 比较第一阶段的作用 |

## 在原 Linux 容器中使用

同步本次变动的代码和文档到原项目根目录。增量包基于 `0f0c1dd`，保留仓库相对路径，含两个微调 YAML 的原始副本。先核对服务器本地改动。历史训练目录已迁至 `experiments/input_ablation/stage2`，旧的 11 月命令使用迁移前路径。权重相对路径和 SHA-256 以 `utils/gaussian_ablation_models.py` 为准。原训练集与验证集保持不变。

```bash
cd /workspace
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate pointgpt
export CUDA_VISIBLE_DEVICES=0
python -B -u tools/run_gaussian_controls.py check
```

`check` 只读取代码、配置、权重文件指纹、数据清单和已存在的训练记录，不加载模型。它还会在 `input_ablation/*/train` 和 `input_ablation/stage2/*/train` 下按 A4 权重指纹和损失权重查找 B1 候选。若出现 `[B1 candidate]`，先核对种子、轮次、完整训练日志及实际权重，程序不会自动采用历史候选。看到 `INPUT_CHECK=PASS` 表示文件检查通过。准备正式执行时再选择下面的一种方式。

**串行训练两组并评估**

```bash
python -u tools/run_gaussian_controls.py all
```

**分开训练，最后统一评估**

```bash
python -u tools/run_gaussian_controls.py train --method B1
python -u tools/run_gaussian_controls.py train --method A0+B3
python -u tools/run_gaussian_controls.py evaluate
```

`train` 不带方法名会顺序训练两组。不要同时启动多个任务写入同一目录。训练和评估可用 `--device` 选择可见 GPU 编号，默认 0。变更目录时，所有命令应使用同样的 `--experiments_root`、`--controls_root` 和 `--output_root`。数据沿用项目下的 `data/ScoreDenoise` 挂载。

## 训练协议

- 分别复用 `distill_10to4_local_finetune.yaml` 和 `distill_10to4_local_endpoint_finetune.yaml`。显式传入 `--epochs 1 --seed 0`，覆盖 YAML 的三轮默认值。核对完整配置与历史 B3 清单，B1 只允许终点权重不同。
- 全量 PUNet 10K、30K、50K，1024 点 patch，0.5%–2% 对数均匀高斯噪声。每轮 6000 个 patch，750 次参数更新。AdamW 重新初始化，学习率 1e-6，权重衰减 0，有效批量 8，微批量 1，梯度裁剪 1。
- 教师节点 [0,2,5,7,10]，学生四步连续反传，局部目标从各步实际输入重算。固定 BN 统计量和 BN 前卷积偏置。B1 只在验证时保留终点诊断，训练不使用终点损失。
- 保留 `VAL_NUM=0`、10K/1%、固定种子 2024、20 个形状、80 个验证 patch 和整云 CD + 0.3 × P2M 选模。第 0 轮参与选模。为对齐历史 B2/B3 的一轮训练预算，若最佳为第 1 轮则测 `ckpt-best.pth`，若最佳为第 0 轮则提示并测第 1 轮 `ckpt-last.pth`。保留两份权重和原始最佳轮记录。汇总表的 `checkpoint_epoch` 是实际评估轮，`best_epoch` 是验证最佳轮。

## 评估、恢复与结果

沿用六模型 PUNet 高斯 10K、50K × 1%、2%、2.5%、3%，每场景 20 朵点云。核对每个场景的文件名、输入角色与内容指纹。FP32，seed 0，推理 patch batch 1，按标称噪声推理一次。关闭 SOR、投影、计时、XYZ 导出。CD 和双向 P2M 乘 10⁴，显式使用 `min_triangle_area=0.0`，每场景逐云等权，八场景等权平均。

- 默认训练输出为 `experiments/input_ablation/gaussian_controls_v1/{b1,a0_b3}/train`。重复执行会核查并跳过完整训练。若某组训练中断，脚本保留现场并停止。原微调器没有轮内续训功能，先移走该组不完整的目录并保留备份，再从原第 6 轮初始化重新训练该组。
- 默认评估输出为 `experiments/punet_gaussian_controls_v1`。重复执行 `evaluate` 可按模型和场景续测。仅在计划、输入、源码、配置及权重一致时继续。已有 ZIP 时只核验。已完成的六模型结果目录无需变动。
- 完成标志为 `ZIP_VERIFIED=PASS`。回传 `experiments/punet_gaussian_controls_v1.zip`。包内有两行 `comparison.csv`、16 行 `summary.csv`、320 行 `per_cloud.csv`、训练记录、计划、环境、逐任务日志和源码配置快照。权重、点云和网格保留在服务器。
- 可以用 `python -u tools/benchmark_gaussian_ablation.py --report_only <解压目录>` 复核并重建本地汇总表。与旧六模型结果按 `points,noise,name` 配对，同时核对 `input_sha256,mesh_sha256`。
