"""用 L_consistency_plus 在指定40个场景执行10步去噪，全部关闭后处理。

PUNet 高斯只评测50K的2.5%和3%，另外四种噪声各8组，PCNet高斯6组。
每云保存CD及两种三角形面积阈值的P2M，均乘1e4。
仅 PUNet/PCNet 高斯50K、3%保存世界坐标XYZ。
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


OTHER_NOISE_FOLDERS = {
    'anisotropic_gaussian': ('cov', '_cov'),
    'laplace': ('lap', '_lap'),
    'discrete': ('discrete', ''),
    'uniform_ball': ('uniform_ball', ''),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=REPO_ROOT /
                        'experiments/L_consistency_plus/ckpt-best.pth')
    parser.add_argument('--config', type=Path, default=None,
                        help='默认读取检查点旁归档的config.yaml')
    parser.add_argument('--data-root', type=Path, default=REPO_ROOT / 'data',
                        help='项目data或具有相同数据结构的compare_methods/data')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--patch-batch', type=int, default=None)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.patch_batch is not None and args.patch_batch < 1:
        parser.error('--patch-batch must be positive')
    return args


def discover_cases(data_root):
    conditions = [('PUNet', 'gaussian', 50000, noise) for noise in (0.025, 0.03)]
    for family in OTHER_NOISE_FOLDERS:
        for resolution in (10000, 50000):
            for noise in (0.01, 0.02, 0.025, 0.03):
                conditions.append(('PUNet', family, resolution, noise))
    for resolution in (10000, 50000):
        for noise in (0.01, 0.02, 0.03):
            conditions.append(('PCNet', 'gaussian', resolution, noise))

    cases = []
    for dataset, family, resolution, noise in conditions:
        if dataset == 'PCNet':
            reference_root = data_root / 'PCNet'
            noisy_dir = reference_root / 'noisy' / f'PCNet_{resolution}_poisson_{noise}'
        else:
            reference_root = data_root / 'ScoreDenoise/PUNet'
            tag = f'PUNet_{resolution}_poisson_{noise}'
            if family == 'gaussian':
                noisy_dir = data_root / 'ScoreDenoise/examples/pointclouds/test' / tag
            else:
                folder, suffix = OTHER_NOISE_FOLDERS[family]
                noisy_dir = data_root / 'other-noise' / folder / f'{tag}{suffix}'
                # 项目旧数据把cov/lap平铺在other-noise，compare_methods按类型分目录。
                if suffix and not noisy_dir.is_dir():
                    noisy_dir = data_root / 'other-noise' / f'{tag}{suffix}'
        clean_dir = reference_root / 'pointclouds/test' / f'{resolution}_poisson'
        mesh_dir = reference_root / 'meshes/test'
        clean_names = {path.stem for path in clean_dir.glob('*.xyz')}
        noisy_names = {path.stem for path in noisy_dir.glob('*.xyz')}
        expected_count = 10 if dataset == 'PCNet' else 20
        if len(clean_names) != expected_count:
            raise ValueError(
                f'{clean_dir}: expected {expected_count} clean clouds, got {len(clean_names)}')
        if noisy_names != clean_names:
            raise ValueError(
                f'{noisy_dir}: missing={sorted(clean_names - noisy_names)}, '
                f'extra={sorted(noisy_names - clean_names)}')
        missing_meshes = sorted(
            name for name in clean_names if not (mesh_dir / f'{name}.off').is_file())
        if missing_meshes:
            raise FileNotFoundError(f'{mesh_dir}: missing meshes {missing_meshes}')
        cases.append({
            'dataset': dataset, 'noise_family': family,
            'resolution': resolution, 'noise': noise,
            'noisy_dir': noisy_dir, 'clean_dir': clean_dir, 'mesh_dir': mesh_dir,
            'names': sorted(clean_names),
            'save_xyz': family == 'gaussian' and resolution == 50000 and noise == 0.03,
        })
    return cases


def xyz_directory(output_dir, case):
    return (output_dir / 'xyz' / case['dataset'] / case['noise_family'] /
            f'{case["resolution"]}_{case["noise"]}')


def infer_case(case, model, cd_metric, device, inference, output_dir):
    import numpy as np
    import torch
    from tools.runner_finetune import patch_based_denoise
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
                model, noisy_norm, case['noise'], **inference)
        except SystemExit as error:
            raise RuntimeError(f'Patch inference stopped before completing {name}') from error
        pred = pred_norm * scale[0] + center[0]
        if pred.shape != noisy.shape:
            raise RuntimeError(f'Unexpected output point count for {name}')
        row = {key: case[key] for key in CONDITION_FIELDS}
        row.update(steps=10, sor='off', cloud=name, noisy_points=len(noisy),
                   pred_points=len(pred), clean_points=len(clean), xyz_path='')
        row.update(compute_metrics(
            pred, clean, case['mesh_dir'] / f'{name}.off', cd_metric, device))
        if case['save_xyz']:
            path = xyz_directory(output_dir, case) / f'{name}.xyz'
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix('.xyz.tmp')
            # 9位有效数字可精确回读float32，保证保存坐标与计算指标时一致。
            np.savetxt(str(temporary), pred.detach().cpu().numpy(), fmt='%.9g')
            temporary.replace(path)
            row['xyz_path'] = str(path)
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
    cloud_count = sum(len(case['names']) for case in cases)
    xyz_count = sum(len(case['names']) for case in cases if case['save_xyz'])
    for case in cases:
        print(f'Checked {case["dataset"]} {case["noise_family"]} '
              f'{case["resolution"]} / {case["noise"]}: {len(case["names"])} clouds, '
              f'save_xyz={case["save_xyz"]}', flush=True)
    print(f'Total: {len(cases)} conditions, {cloud_count} clouds, '
          f'{xyz_count} XYZ outputs; T=10, SOR=off', flush=True)
    if args.dry_run:
        return
    if output_dir.exists():
        raise FileExistsError(f'Choose a new --output-dir: {output_dir}')

    import torch
    from extensions.chamfer_dist import ChamferDistanceL2
    from tools import builder
    from utils import misc
    from utils.config import cfg_from_yaml_file

    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('PointGPT inference requires a visible CUDA device.')
    torch.cuda.set_device(device)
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
    inference = {
        'patch_size': int(config.npoints),
        'seed_ratio': 3,
        'patch_batch': args.patch_batch or int(config.get('test_patch_batch', 2)),
        'num_steps': 10,
        'step_size': float(config.langevin.step_size),
        'decay': float(config.langevin.decay),
        'fuse_tau_ratio': float(config.get('fuse_tau_ratio', 0.5)),
    }
    builder.inject_ablation(config)
    model = builder.model_builder(config.model)
    builder.load_model(model, str(checkpoint))
    model = model.to(device).eval()
    cd_metric = ChamferDistanceL2().to(device)

    output_dir.mkdir(parents=True)
    info = {
        'status': 'running', 'checkpoint': str(checkpoint),
        'checkpoint_bytes': checkpoint.stat().st_size, 'config': str(config_path),
        'data_root': str(data_root), 'inference': inference,
        'sor': 'off', 'postprocessing': 'none',
        'seed': args.seed, 'device': str(device),
        'gpu': torch.cuda.get_device_name(device),
        'torch': torch.__version__, 'cuda': torch.version.cuda,
        'p2m_min_triangle_areas': [0.0, 0.005], 'metrics_scale': 1e4,
        'xyz_coordinates': 'world coordinates, float32 round-trip precision',
        'expected_conditions': len(cases), 'expected_clouds': cloud_count,
        'expected_xyz_files': xyz_count,
        'completed_conditions': 0, 'completed_clouds': 0, 'saved_xyz_files': 0,
        'noisy_dirs': [str(case['noisy_dir']) for case in cases],
    }
    info_path = output_dir / 'run_info.json'
    info_path.write_text(json.dumps(info, indent=2), encoding='utf-8')
    cloud_fields = CONDITION_FIELDS + [
        'steps', 'sor', 'cloud', 'noisy_points', 'pred_points', 'clean_points', 'xyz_path'] + METRICS
    summary_fields = CONDITION_FIELDS + [
        'steps', 'sor', 'n_clouds'] + METRICS + ['noisy_dir', 'xyz_dir']
    try:
        with (output_dir / 'per_cloud.csv').open('x', newline='') as cloud_file, \
                (output_dir / 'summary.csv').open('x', newline='') as summary_file:
            cloud_writer = csv.DictWriter(cloud_file, fieldnames=cloud_fields)
            summary_writer = csv.DictWriter(summary_file, fieldnames=summary_fields)
            cloud_writer.writeheader()
            summary_writer.writeheader()
            with torch.no_grad():
                for case in cases:
                    rows = []
                    for row in infer_case(
                            case, model, cd_metric, device, inference, output_dir):
                        cloud_writer.writerow(row)
                        cloud_file.flush()
                        rows.append(row)
                        info['completed_clouds'] += 1
                        info['saved_xyz_files'] += bool(row['xyz_path'])
                        print(f'{case["dataset"]} {case["noise_family"]} '
                              f'{case["resolution"]} / {case["noise"]} {row["cloud"]}: '
                              f'CD={row[METRICS[0]]:.6f} P2M(0)={row[METRICS[1]]:.6f} '
                              f'P2M(0.005)={row[METRICS[2]]:.6f}', flush=True)
                    if len(rows) != len(case['names']):
                        raise RuntimeError(f'Incomplete condition: {case["noisy_dir"]}')
                    summary = {key: case[key] for key in CONDITION_FIELDS}
                    summary.update(
                        steps=10, sor='off', n_clouds=len(rows), noisy_dir=str(case['noisy_dir']),
                        xyz_dir=str(xyz_directory(output_dir, case)) if case['save_xyz'] else '')
                    summary.update(
                        (key, statistics.mean(row[key] for row in rows)) for key in METRICS)
                    summary_writer.writerow(summary)
                    summary_file.flush()
                    info['completed_conditions'] += 1
                    info_path.write_text(json.dumps(info, indent=2), encoding='utf-8')
        if info['saved_xyz_files'] != xyz_count:
            raise RuntimeError('Incomplete selected XYZ outputs')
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

