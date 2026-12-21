# 迭代权衡图的 T10 耗时更新

`t10_punet10k_efficiency_20261208.csv` 摘录用户在 2026-12-08 会话中提供的最终
PointGPT T10 效率汇总中的配置、样本数和耗时列，不是本地执行产生的新结果。
三个场景均为 PUNet 高斯 10K、patch_batch=2、SOR off、warmup=2、repeats=3，
每场景20云/60条计时。等权平均耗时为 8.260198124938888 秒/云。

用户明确要求只替换图中 T10 耗时，T5/T15/T20 保留原测量值，全部 CD 仍从原迭代
扫描 CSV 读取。T10 的原始 CD 仍约为 2.8668，不替换为独立重测的 2.8662。
所有图表中的 CD 标签按用户要求截断至三位小数，不四舍五入：
T5/T10/T15/T20 分别显示 3.417、2.866、2.867、2.896；原始值、曲线坐标、
比较计算及导出数值保持完整精度。
这些时间来自不同测量批次，不能称为同一次受控迭代计时扫描；新运行的硬件、
权重和逐次计时记录尚未独立核验。原始结果 CSV 不会被修改。

在项目根目录执行（CPU 绘图，无需 CUDA）：

```powershell
& 'C:\Users\admin\.conda\envs\pointgpt310\python.exe' tools/plot_iteration_tradeoff.py `
  --results-root 'D:\0-aliyun\rebuttle修改实验结果\home\sapi\zhy\pointgpt-claude\rebuttle修改实验结果' `
  --t10-latency-csv tools/plot_data/t10_punet10k_efficiency_20261208.csv `
  --output-dir experiments/iteration_tradeoff_t10_remeasured
```

默认输出一张 `iteration_tradeoff.png` 及来源记录 `iteration_tradeoff.sources.json`。
按用户要求，图底部不显示四行说明，并收紧下方留白；数据、坐标轴、图例与星形标记保留。
T10 时间来自独立重测、其余时间与全部 CD 来自原扫描的信息保留在控制台及 JSON 中。
JSON 记录实际绘图值、原始与替换后的时间、每场景来源及原扫描的上下文。
加 `--format pdf` 可输出 PDF。

该更新参数仅用于单图模式，不与 `--full-report` 联用，且 `--steps` 必须包含10。
不加该参数时保留原绘图行为。若用 `--noise-levels` 选单个场景，只替换该场景的
T10 耗时；不会误用三场景平均值。
