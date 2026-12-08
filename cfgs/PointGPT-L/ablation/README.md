# 消融实验（对应论文 Method 章 M1–M4 + 框架级）

## 八场景批量重评（2026-12，已有 checkpoint，无需重新训练）

在 Docker 内激活 `pointgpt`，进入 `/workspace` 后运行：

```bash
CUDA_VISIBLE_DEVICES=0 python tools/infer_ablation_punet.py \
  --ablation-root experiments/ablation \
  --full-checkpoint experiments/L_consistency_plus/ckpt-best.pth \
  --data-root data \
  --output-dir experiments/ablation_PUNet8_T10_noSOR
```

默认串行运行 scratch、FC head、decoder reinit、无展开训练、无 P2M 训练项、
T=1 推理、无软融合及 full，共 8 个变体 × 8 个条件 × 20 云 = 1280 云。
条件为 PUNet 高斯 10K/50K × 1%/2%/2.5%/3%。原始坐标回归 PointGPT 不在队列内。
全部关闭 SOR 和其他后处理，不保存 XYZ；仅输出 `summary.csv`（64 行条件均值）、
`per_cloud.csv`（1280 行）、`overall.csv`（8 行，八条件等权平均）及 `run_info.json`。
三个指标为 CD、P2M(area=0)、P2M(area=0.005)，均为归一化后的平方双向距离和 ×1e4。

除 T=1 推理外，其余均为 T=10、eta=.3、gamma=.95；T=1 按原 `abl_T1.yaml`
保留 eta=1.0，故它是原有单步推理基线，不是只改变 T 的敏感性实验。
无软融合只将跨 patch `fuse_tau_ratio` 置 0，不改组内融合；full/T1/无软融合共用
主模型 checkpoint，其余依次读取 `abl_scratch`、`abl_fc_decoder`、`abl_decoder_reinit`、
`abl_single_step`、`abl_no_p2m` 子目录中的 `ckpt-best.pth`。测试时严格加载全部权重，
不会重新初始化 decoder 或 FC head；无 P2M 训练项的模型仍计算 P2M 评测指标。

每个 checkpoint 优先读取同目录归档 `config.yaml`；没有归档时显式回退到本仓库
对应消融配置，并在日志/JSON 记录来源。当前五个消融的归档配置缺失，参数键及形状
已核对兼容，但无法仅凭权重确认历史训练日程。可追加 `--dry-run` 仅检查文件、配置
和数据配对（不加载 checkpoint 张量，不运行 GPU、不创建输出）。`--variants full t1`
可选子集，`--patch-batch 1` 可减小批量。输出目录必须不存在；失败记录保留，重跑用新目录。

## PCNet 高斯 10K 两场景五项消融（已有 checkpoint，无需重新训练）

在 Docker 内激活 `pointgpt`，进入 `/workspace`，同步最新脚本后运行：

```bash
CUDA_VISIBLE_DEVICES=0 python tools/infer_ablation_punet.py \
  --suite pcnet-gaussian-10k \
  --variants scratch t1 single_step_train no_p2m equal_fusion \
  --ablation-root experiments/ablation \
  --full-checkpoint experiments/L_consistency_plus/ckpt-best.pth \
  --data-root data \
  --patch-batch 2 \
  --device cuda:0 \
  --output-dir "experiments/ablation_PCNet10k_1p2p_$(date +%Y%m%d_%H%M%S)_$$"
```

此模式默认顺序即上述五项，可省略 `--variants`，也可用它选择子集。
只读取 PCNet 高斯 10K 的 1%/2% 两个场景，每场景 10 云：
5 变体 × 2 条件 × 10 云 = 100 次整云评测，不加入 full/FC head/decoder reinit。
仍为无 SOR、无其他后处理、不保存 XYZ；所有变体都计算 CD、P2M(area=0)、
P2M(area=0.005)，质量指标均乘 1e4。

| 变体 | 使用的已训练 checkpoint | 推理设置 |
|---|---|---|
| `scratch` | `experiments/ablation/abl_scratch/ckpt-best.pth` | T=10，eta=0.3 |
| `t1` | `experiments/L_consistency_plus/ckpt-best.pth` | T=1，eta=1.0 |
| `single_step_train` | `experiments/ablation/abl_single_step/ckpt-best.pth` | T=10，eta=0.3 |
| `no_p2m` | `experiments/ablation/abl_no_p2m/ckpt-best.pth` | T=10，eta=0.3；仍计算 P2M 评测指标 |
| `equal_fusion` | `experiments/L_consistency_plus/ckpt-best.pth` | T=10，eta=0.3；跨 patch fuse_tau_ratio=0 |

`scratch` 指已从随机初始化训练完成的模型，测试时严格加载其权重，不重新随机初始化。
T=1 沿用原单步推理基线的 eta=1.0；其余变体统一 T10。
无软融合只关闭跨 patch 加权，组内融合保持原设置。

数据路径（相对 `--data-root`）：
- 干净点云：`PCNet/pointclouds/test/10000_poisson`。
- 噪声点云：`PCNet/noisy/PCNet_10000_poisson_0.01` 和 `PCNet/noisy/PCNet_10000_poisson_0.02`。
- 参考 mesh：`PCNet/meshes/test`；每个场景的 noisy/clean/mesh 必须同名配对。

输出：`summary.csv`（10行）、`per_cloud.csv`（100行）、`overall.csv`（5行，
每个变体对两个场景等权平均）及 `run_info.json`，行数不含表头。
归档配置优先、配置回退、输出目录不得存在等规则沿用前述流程。
可追加 `--dry-run` 只做文件/配置/数据配对预检，不运行推理或创建输出目录。


## 两模型泛化消融（T=10，无 SOR，不保存 XYZ）

仍在 Docker 内已激活的 `pointgpt` 环境、`/workspace` 下运行：

```bash
CUDA_VISIBLE_DEVICES=0 python tools/infer_ablation_punet.py \
  --suite generalization \
  --ablation-root experiments/ablation \
  --data-root data \
  --output-dir experiments/ablation2_generalization_T10_noSOR
```

此模式默认且只支持 `fc_head`、`decoder_reinit`（可用 `--variants` 选择其中一个），
不加载或重跑 full/原始 PointGPT。两个模型均 T=10、eta=.3、gamma=.95、seed_ratio=3、
跨 patch fuse_tau_ratio=.5；关闭全部后处理，严格加载已有训练权重，不重新初始化 decoder。

- PUNet：anisotropic Gaussian（cov）、Laplace（lap）、discrete、uniform_ball，
  各 10K/50K × 1%/2%/2.5%/3%，32 条件 × 20 云 = 640 云。
- PCNet：高斯 10K/50K × 1%/2%/3%，6 条件 × 10 云 = 60 云。
- 每模型 38 条件、700 云；合计 76 条件、1400 云。

本轮若不需要 Laplace，在上述命令追加 `--exclude-punet-noise laplace`，并使用新输出目录
（例如 `experiments/ablation2_generalization_noLaplace_T10_noSOR`）。此时只测试 PUNet 的
cov、discrete、uniform_ball（24条件480云）及 PCNet 高斯（6条件60云）：
每模型30条件540云，两个模型共60条件1080云。排除的噪声在文件预检前就被跳过，
不会读取 Laplace 输入；运行记录会保存排除列表。默认不加此参数仍保留完整四种噪声。

使用用户既有 `data/other-noise`，cov/lap 优先读取各自子目录，兼容旧平铺
`PUNet_*_cov`/`PUNet_*_lap`。不切换到其他生成版本的四噪声数据集。
这38个输入目录已只读核对，与主模型 `L_consistency_plus_T10_40scenes_noSOR` 对应输入一致。

输出仍为 `summary.csv`（76行）、`per_cloud.csv`（1400行）、`overall.csv`（2行）及
`run_info.json`，只含 CD/双 P2M 指标与运行信息，无 XYZ。`summary.csv` 按数据集、
噪声类型、分辨率和强度区分条件；`overall.csv` 是每模型38个条件的等权平均，
不是各数据集/噪声类型等权平均。配置回退与输出目录保护同上；可追加 `--dry-run` 预检。

## 历史训练与三场景测试说明（旧流程）

消融表共 8 行；评测统一用 PUNet 高斯 10k 的 1%/2%/3%（改 `cfgs/dataset_configs/ScoreDenoise.yaml`
的 `TEST_NOISY_DIR` + `TEST_NOISE` 切噪声级）。全部实验与主实验同训练日程（120 epoch、同 lr、同选模型）。

## 一览

| # | 消融表的行 | 验证的模块 | 配置 | 是否重训 |
|---|---|---|---|---|
| 1 | Full method | 基准 | `../finetune_scoredenoise.yaml` | 已有 |
| 2 | w/o pre-training (scratch) | 框架级：预训练有效性 | 同上（改命令行） | 🔴 是 |
| 3 | naive transfer | 框架级：适配必要性 | 上游原始 PointGPT 代码 | 已在跑 |
| 4 | fresh FC head (PMI-style) | M1 复用预训练 decoder | `abl_fc_decoder.yaml` | 🔴 是 |
| 5 | w/o unrolled training | M3 | `abl_single_step_train.yaml` | 🔴 是 |
| 6 | w/o surface term (λ=0) | M2 | `abl_no_p2m.yaml` | 🔴 是 |
| 7 | single-step inference (T=1) | M4 | `abl_T1.yaml` | 🟢 只测试 |
| 8 | w/o soft fusion | M4 | `abl_equal_fusion.yaml` | 🟢 只测试 |
| — | (诊断，不进表) SOR off | P2M 诊断 | `abl_no_sor.yaml` | 🟢 只测试 |

## 需重训的（②④⑤⑥，串行排队）

```bash
# ② scratch —— 注意：--scratch_model 且【不加 --ckpts】
CUDA_VISIBLE_DEVICES=0 python main.py \
  --config cfgs/PointGPT-L/finetune_scoredenoise.yaml \
  --scratch_model --exp_name abl_scratch --val_freq 5

# ④ PMI 式换头
CUDA_VISIBLE_DEVICES=0 python main.py \
  --config cfgs/PointGPT-L/ablation/abl_fc_decoder.yaml \
  --finetune_model --exp_name abl_fc_decoder \
  --ckpts pretrainModel/L/post_pretrained.pth --val_freq 5

# ⑤ 单步训练（⑥ 同理换 abl_no_p2m.yaml / exp_name）
CUDA_VISIBLE_DEVICES=0 python main.py \
  --config cfgs/PointGPT-L/ablation/abl_single_step_train.yaml \
  --finetune_model --exp_name abl_single_step \
  --ckpts pretrainModel/L/post_pretrained.pth --val_freq 5
```

训练完测试：**用训练时的同一份 yaml**（消融开关经 inject_ablation 自动贯通到测试），
`--ckpts` 指向该实验自己的 `ckpt-best.pth`：

```bash
CUDA_VISIBLE_DEVICES=0 python main.py \
  --config cfgs/PointGPT-L/ablation/abl_fc_decoder.yaml \
  --test --exp_name abl_fc_decoder \
  --ckpts experiments/abl_fc_decoder/ablation/abl_fc_decoder/ckpt-best.pth
```

## 只需测试的（⑦⑧+诊断，用完整方法的 best ckpt，今天就能出数）

```bash
BEST=experiments/finetune_scoredenoise/PointGPT-L/<你的主实验>/ckpt-best.pth
for CFG in abl_T1 abl_equal_fusion abl_no_sor; do
  CUDA_VISIBLE_DEVICES=0 python main.py \
    --config cfgs/PointGPT-L/ablation/$CFG.yaml \
    --test --exp_name $CFG --ckpts $BEST
done
```

加分项：把 `abl_T1.yaml` 的 `num_steps` 依次改 1/5/10/20/30 各测一次，
画 CD/P2M vs 推理步数曲线（比表格单行更有说服力）。

## 注意

- 可视化输出已按 `exp_name` 分目录（`runner_finetune.py` 的 test()），多组测试不再互相覆盖。
- `scratch` 与 naive 的区别：scratch = **适配后的架构**随机初始化（证预训练价值）；
  naive = 原始 PointGPT 未适配直接微调（证适配价值）。两行都要。
- 每个实验独立 `--exp_name`，checkpoint 互不覆盖。
