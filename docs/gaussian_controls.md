# PUNet 高斯噪声补充消融

本轮使用 `--a0`，只训练 A0+B1、A0+B2。两组分别从 A0 第 6 轮初始化，各用一个新优化器。已有 A0 和 A0+B3 的结果可直接参加比较，前八个模型无需重跑。

| 命令选项 | 方法 | 初始权重 | 局部权重 | 终点权重 | 训练子目录 |
|---|---|---|---:|---:|---|
| `--a0` | A0+B1 | A0 第 6 轮 | 1 | 0 | `a0_b1/train` |
| `--a0` | A0+B2 | A0 第 6 轮 | 0 | 1 | `a0_b2/train` |
| 无，上一批 | B1 | A4 第 6 轮 | 1 | 0 | `b1/train` |
| 无，上一批 | A0+B3 | A0 第 6 轮 | 1 | 1 | `a0_b3/train` |

## 同步代码

沿用上批运行成功的 Linux 容器、项目和挂载。增量包基于 `f2cd950`，只包含项目相对路径下的代码、配置、测试和文档。已同步代码可跳过安装。使用增量包时将其放到 `/workspace`。以下 Bash 命令先备份包内同名文件再解压。若服务器有需要保留的本地修改，先合并再执行预检。

```bash
(
  set -e
  cd /workspace
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate pointgpt
  bundle=punet_gaussian_a0_controls_bundle.zip
  python -m zipfile -t "$bundle"
  backup=$(mktemp -d /workspace/a0_controls_backup.XXXXXX)
  echo "Backup: $backup"
  for f in tools/{run_gaussian_controls,benchmark_gaussian_ablation,benchmark_teacher10_six}.py \
           utils/{gaussian_controls,gaussian_ablation}.py docs/gaussian_controls.md \
           tests/test_gaussian_controls.py cfgs/PointGPT-L/distill_10to4_{local,endpoint_only}_finetune.yaml
  do
    if [ -f "$f" ]; then cp --parents "$f" "$backup/"; fi
  done
  python -m zipfile -e "$bundle" .
)
```

默认使用以下两个权重。程序按 `utils/gaussian_ablation_models.py` 校验 SHA-256。本轮不依赖 A4、上一批微调目录或结果 ZIP。

- Teacher10 第 95 轮 `experiments/L_consistency_plus/ckpt-best.pth`
- A0 第 6 轮 `experiments/input_ablation/stage2/basic_10to4_seed0_20261118_084517_40/train/ckpt-best.pth`

## 在原 Linux 容器中运行

**只读预检**

```bash
cd /workspace
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate pointgpt
export CUDA_VISIBLE_DEVICES=0
python -B -u tools/run_gaussian_controls.py check --a0
```

预检读取代码、配置、权重文件指纹、训练形状数、八场景输入指纹和已存在的训练记录，不加载模型、不启动 GPU 任务。确认输出显示 A0+B1、A0+B2 且出现 `INPUT_CHECK=PASS`。预检无法验证 CUDA、PyTorch3D 和原项目扩展是否可用。正式执行时在同一环境中选择下列一种方式。

**串行训练两组并统一评估**

```bash
python -u tools/run_gaussian_controls.py all --a0
```

**分开训练，最后统一评估**

```bash
python -u tools/run_gaussian_controls.py train --a0 --method A0+B1
python -u tools/run_gaussian_controls.py train --a0 --method A0+B2
python -u tools/run_gaussian_controls.py evaluate --a0
```

省略 `--a0` 会选择上一批。旧版 `check` 仍会按 A4 权重指纹和局部损失查找历史 B1 候选，程序不会自动复用。`train` 不带方法名会顺序训练两组。不要同时启动多个任务写入同一目录。训练和评估可用 `--device` 选择可见 GPU 编号，默认 0。变更目录时，所有命令应使用同样的 `--experiments_root`、`--controls_root` 和 `--output_root`。数据沿用项目下的 `data/ScoreDenoise` 挂载。

## 训练协议

- A0+B1 使用 `distill_10to4_local_finetune.yaml`。A0+B2 使用 `distill_10to4_endpoint_only_finetune.yaml`，显式记录历史 B2 的默认权重 0/1，沿用纯终点损失实现。上一批 A0+B3 使用 `distill_10to4_local_endpoint_finetune.yaml`。统一传入 `--epochs 1 --seed 0` 覆盖 YAML 的三轮默认值。除两项损失权重外，解析后的训练配置须与历史 B3 一致。
- 全量 PUNet 10K、30K、50K，1024 点 patch，0.5%–2% 对数均匀高斯噪声。每轮 6000 个 patch，750 次参数更新。AdamW 重新初始化，学习率 1e-6，权重衰减 0，有效批量 8，微批量 1，梯度裁剪 1。
- 教师节点 [0,2,5,7,10]，学生四步连续反传。固定 BN 统计量和 BN 前卷积偏置。A0+B1 从各步学生实际输入重算教师局部目标，训练不使用终点损失。A0+B2 只从初始带噪输入计算 Teacher10 终点，训练不使用局部损失。两者都保留验证时的终点诊断。
- 保留 `VAL_NUM=0`、10K/1%、固定种子 2024、20 个形状、80 个验证 patch 和整云 CD + 0.3 × P2M 选模。第 0 轮参与选模。为对齐历史 B2/B3 的一轮训练预算，若最佳为第 1 轮则测 `ckpt-best.pth`，若最佳为第 0 轮则提示并测第 1 轮 `ckpt-last.pth`。保留两份权重和原始最佳轮记录。汇总表的 `checkpoint_epoch` 是实际评估轮，`best_epoch` 是验证最佳轮。

## 评估、恢复与结果

沿用六模型 PUNet 高斯 10K、50K × 1%、2%、2.5%、3%，每场景 20 朵点云。核对每个场景的文件名、输入角色与内容指纹。FP32，seed 0，推理 patch batch 1，按标称噪声推理一次。关闭 SOR、投影、计时、XYZ 导出。CD 和双向 P2M 乘 10⁴，显式使用 `min_triangle_area=0.0`，每场景逐云等权，八场景等权平均。

- 本轮训练输出为 `experiments/input_ablation/gaussian_a0_controls_v1/{a0_b1,a0_b2}/train`。训练后核对两组验证清单 SHA-256 与上批 A0+B3 一致，包括形状名称和 patch 中心索引。重复执行会核查并跳过已完成的训练。训练中断时保留现场并停止。原微调器不支持轮内续训，需先备份并移开该组不完整的训练目录，再从 A0 第 6 轮重新训练该组。
- 本轮评估输出为 `experiments/punet_gaussian_a0_controls_v1`。重复执行 `evaluate --a0` 可按模型和场景续测。仅在计划、输入、源码、配置及权重一致时继续。已有 ZIP 时，`all --a0` 和 `evaluate --a0` 只核验。上一批的 `gaussian_controls_v1`、`punet_gaussian_controls_v1` 和六模型的 `punet_gaussian_ablation_v1` 均保留。
- 完成标志为 `ZIP_VERIFIED=PASS`。回传 `experiments/punet_gaussian_a0_controls_v1.zip`。包内有两行 `comparison.csv`、16 行 `summary.csv`、320 行 `per_cloud.csv`、训练记录、计划、环境、逐任务日志和源码配置快照。权重、点云和网格保留在服务器。
- 可以用 `python -u tools/benchmark_gaussian_ablation.py --report_only <解压目录>` 复核并重建本地汇总表。与原六模型和上一批结果按 `points,noise,name` 配对，同时核对 `input_sha256,mesh_sha256`。
