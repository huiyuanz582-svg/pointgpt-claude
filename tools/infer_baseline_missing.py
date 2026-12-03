"""用 baseline_L 检查点补推理 PUNet 的 18 组数据，只保存指标。

范围为高斯 0.025 两组，以及 discrete、uniform_ball 各八组。
data-root 下应有 ScoreDenoise/PUNet、ScoreDenoise/examples/pointclouds/test、
other-noise/discrete 和 other-noise/uniform_ball。
沿用 baseline-original-pointgpt 的坐标回归前向、单步更新和等权跨 patch 融合。
SOR 默认开启，与历史 baseline 结果一致，可用 --sor off 切换。
"""

import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / 'tools'))
from eval_saved_xyz import CONDITION_FIELDS, METRICS, compute_metrics, load_points


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=REPO_ROOT /
                        'experiments/ablation/base-pointgpt/baseline_L/ckpt-best.pth')
    parser.add_argument('--config', type=Path, default=None,
                        help='默认读取检查点旁归档的 config.yaml')
    parser.add_argument('--data-root', type=Path, default=REPO_ROOT / 'data',
                        help='compare_methods/data，或具有同样数据结构的已挂载目录')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--sor', choices=('on', 'off'), default='on')
    parser.add_argument('--patch-batch', type=int, default=None)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.patch_batch is not None and args.patch_batch < 1:
        parser.error('--patch-batch must be positive')
    return args


def discover_cases(data_root):
    punet_root = data_root / 'ScoreDenoise/PUNet'
    cases = []
    for family in ('gaussian', 'discrete', 'uniform_ball'):
        noises = (0.025,) if family == 'gaussian' else (0.01, 0.02, 0.025, 0.03)
        for resolution in (10000, 50000):
            clean_dir = punet_root / 'pointclouds/test' / f'{resolution}_poisson'
            mesh_dir = punet_root / 'meshes/test'
            clean_names = {path.stem for path in clean_dir.glob('*.xyz')}
            if len(clean_names) != 20:
                raise ValueError(f'{clean_dir}: expected 20 clean clouds, got {len(clean_names)}')
            for noise in noises:
                noisy_root = (
                    data_root / 'ScoreDenoise/examples/pointclouds/test'
                    if family == 'gaussian' else data_root / 'other-noise' / family)
                noisy_dir = noisy_root / f'PUNet_{resolution}_poisson_{noise}'
                noisy_names = {path.stem for path in noisy_dir.glob('*.xyz')}
                if noisy_names != clean_names:
                    raise ValueError(
                        f'{noisy_dir}: missing={sorted(clean_names - noisy_names)}, '
                        f'extra={sorted(noisy_names - clean_names)}')
                missing_meshes = sorted(
                    name for name in clean_names if not (mesh_dir / f'{name}.off').is_file())
                if missing_meshes:
                    raise FileNotFoundError(f'{mesh_dir}: missing meshes {missing_meshes}')
                cases.append({
                    'dataset': 'PUNet', 'noise_family': family,
                    'resolution': resolution, 'noise': noise,
                    'noisy_dir': noisy_dir, 'clean_dir': clean_dir, 'mesh_dir': mesh_dir,
                    'names': sorted(clean_names),
                })
    return cases


def infer_case(case, model, cd_metric, device, patch_size, patch_batch, sor):
    import torch
    from tools.runner_finetune import patch_based_denoise, sor_filter
    from utils.p2m_loss import normalize_sphere

    for name in case['names']:
        clean = load_points(case['clean_dir'] / f'{name}.xyz', device)
        noisy = load_points(case['noisy_dir'] / f'{name}.xyz', device)
        if len(clean) != case['resolution'] or noisy.shape != clean.shape:
            raise ValueError(f'Unexpected clean/noisy point count for {case["noisy_dir"] / name}')
        _, center, scale = normalize_sphere(clean.unsqueeze(0))
        if not torch.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError(f'Degenerate clean cloud: {name}')
        noisy_norm = (noisy - center[0]) / scale[0]
        try:
            pred_norm = patch_based_denoise(
                model, noisy_norm, case['noise'],
                patch_size=patch_size, seed_ratio=3, patch_batch=patch_batch,
                num_steps=1, step_size=1.0, decay=0.95, fuse_tau_ratio=0.0)
        except SystemExit as error:
            raise RuntimeError(f'Patch inference stopped before completing {name}') from error
        if sor == 'on':
            pred_norm = sor_filter(pred_norm).to(device)
        pred = pred_norm * scale[0] + center[0]
        row = {key: case[key] for key in CONDITION_FIELDS}
        row.update(sor=sor, cloud=name, noisy_points=len(noisy),
                   pred_points=len(pred), clean_points=len(clean))
        row.update(compute_metrics(
            pred, clean, case['mesh_dir'] / f'{name}.off', cd_metric, device))
        yield row


def main():
    args = parse_args()
    checkpoint = args.checkpoint.resolve()
    config_path = (args.config or checkpoint.with_name('config.yaml')).resolve()
    data_root = args.data_root.resolve()
    output_dir = args.output_dir.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    cases = discover_cases(data_root)
    for case in cases:
        print(f'Checked {case["noise_family"]} {case["resolution"]} / {case["noise"]}: '
              f'{len(case["names"])} clouds', flush=True)
    print(f'Total: {len(cases)} conditions, 360 clouds; SOR={args.sor}', flush=True)
    if args.dry_run:
        return
    if output_dir.exists():
        raise FileExistsError(f'Choose a new --output-dir: {output_dir}')

    import torch
    from extensions.chamfer_dist import ChamferDistanceL2
    from models.PointGPTBaseline import BaselinePointTransformer
    from tools import builder
    from utils import misc
    from utils.config import cfg_from_yaml_file

    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('Baseline inference requires a visible CUDA device.')
    torch.cuda.set_device(device)
    # 归档配置引用项目内的数据 YAML，统一从项目根目录解析。
    os.chdir(REPO_ROOT)
    config = cfg_from_yaml_file(str(config_path))
    cpu_threads = int(config.get('cpu_threads', 8))
    if cpu_threads > 0:
        torch.set_num_threads(cpu_threads)
    torch.backends.cudnn.benchmark = True
    gpu_fraction = float(config.get('gpu_mem_fraction', 0))
    if gpu_fraction > 0:
        torch.cuda.set_per_process_memory_fraction(gpu_fraction, device)
    misc.set_random_seed(args.seed)
    patch_size = int(config.npoints)
    patch_batch = args.patch_batch or int(config.get('test_patch_batch', 2))
    model = BaselinePointTransformer(config.model)
    builder.load_model(model, str(checkpoint))
    model = model.to(device).eval()
    cd_metric = ChamferDistanceL2().to(device)

    output_dir.mkdir(parents=True)
    info = {
        'status': 'running',
        'checkpoint': str(checkpoint),
        'checkpoint_bytes': checkpoint.stat().st_size,
        'config': str(config_path),
        'data_root': str(data_root),
        'model_forward': 'baseline-original-pointgpt@8ddfd3d coordinate regression',
        'steps': 1, 'step_size': 1.0, 'seed_ratio': 3, 'fuse_tau_ratio': 0.0,
        'patch_size': patch_size, 'patch_batch': patch_batch,
        'sor': args.sor, 'sor_nb_neighbors': 20, 'sor_std_ratio': 2.0,
        'seed': args.seed, 'device': str(device),
        'gpu': torch.cuda.get_device_name(device),
        'torch': torch.__version__, 'cuda': torch.version.cuda,
        'p2m_min_triangle_areas': [0.0, 0.005],
        'metrics_scale': 1e4,
        'expected_conditions': len(cases), 'expected_clouds': 360,
        'completed_conditions': 0, 'completed_clouds': 0,
        'noisy_dirs': [str(case['noisy_dir']) for case in cases],
    }
    info_path = output_dir / 'run_info.json'
    info_path.write_text(json.dumps(info, indent=2), encoding='utf-8')
    per_cloud_fields = CONDITION_FIELDS + [
        'sor', 'cloud', 'noisy_points', 'pred_points', 'clean_points'] + METRICS
    summary_fields = CONDITION_FIELDS + ['sor', 'n_clouds'] + METRICS + ['noisy_dir']
    try:
        with (output_dir / 'per_cloud.csv').open('x', newline='') as per_cloud_file, \
                (output_dir / 'summary.csv').open('x', newline='') as summary_file:
            cloud_writer = csv.DictWriter(per_cloud_file, fieldnames=per_cloud_fields)
            summary_writer = csv.DictWriter(summary_file, fieldnames=summary_fields)
            cloud_writer.writeheader()
            summary_writer.writeheader()
            with torch.no_grad():
                for case in cases:
                    rows = []
                    for row in infer_case(
                            case, model, cd_metric, device, patch_size, patch_batch, args.sor):
                        cloud_writer.writerow(row)
                        per_cloud_file.flush()
                        rows.append(row)
                        info['completed_clouds'] += 1
                        print(f'{case["noise_family"]} {case["resolution"]} / {case["noise"]} '
                              f'{row["cloud"]}: CD={row[METRICS[0]]:.6f} '
                              f'P2M(0)={row[METRICS[1]]:.6f} '
                              f'P2M(0.005)={row[METRICS[2]]:.6f}', flush=True)
                    if len(rows) != 20:
                        raise RuntimeError(f'Incomplete condition: {case["noisy_dir"]}')
                    summary = {key: case[key] for key in CONDITION_FIELDS}
                    summary.update(sor=args.sor, n_clouds=len(rows), noisy_dir=str(case['noisy_dir']))
                    summary.update(
                        (key, statistics.mean(row[key] for row in rows)) for key in METRICS)
                    summary_writer.writerow(summary)
                    summary_file.flush()
                    info['completed_conditions'] += 1
                    info_path.write_text(json.dumps(info, indent=2), encoding='utf-8')
        info['status'] = 'complete'
    except BaseException as error:
        info['status'] = 'failed'
        info['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        info_path.write_text(json.dumps(info, indent=2), encoding='utf-8')
    print(f'Completed. Summary: {output_dir / "summary.csv"}', flush=True)


if __name__ == '__main__':
    main()

