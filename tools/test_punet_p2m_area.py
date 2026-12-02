"""用 main.py --test 批量评测 PUNet，显式指定 P2M 三角形面积阈值。

默认覆盖 10K/50K × 1%/2%/2.5%/3%，T=10，关闭 SOR，阈值 0.0。
六组测试使用 --noise-levels 0.01 0.02 0.03。先用 --dry-run 核对输入路径。
在与本脚本相同的 Python 环境中运行 main.py，每个条件保存独立配置、日志和逐云 CSV。
"""

import argparse
import copy
import csv
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path,
                        default=REPO_ROOT / 'cfgs/PointGPT-L/finetune_scoredenoise.yaml')
    parser.add_argument('--checkpoint', type=Path, default=Path(
        '/home/sapi/zhy/pointgpt-claude/experiments/L_consistency_plus/ckpt-best.pth'))
    parser.add_argument('--data-root', type=Path, default=REPO_ROOT / 'data/ScoreDenoise')
    parser.add_argument('--noisy-root', type=Path, default=None,
                        help='其下包含 PUNet_<点数>_poisson_<噪声值>，默认 data-root/examples/pointclouds/test')
    parser.add_argument('--noise-levels', type=float, nargs='+',
                        choices=(0.01, 0.02, 0.025, 0.03), default=[0.01, 0.02, 0.025, 0.03])
    parser.add_argument('--steps', type=int, default=10)
    parser.add_argument('--sor', choices=('off', 'on'), default='off')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--min-triangle-area', type=float, default=0.0)
    parser.add_argument('--output-dir', type=Path, required=True,
                        help='新建结果目录，保存每组配置、日志、per_cloud.csv 和总 summary.csv')
    parser.add_argument('--dry-run', action='store_true', help='只核对配置和数据文件清单')
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps must be positive')
    if not math.isfinite(args.min_triangle_area) or args.min_triangle_area < 0:
        parser.error('--min-triangle-area must be finite and nonnegative')
    if len(args.noise_levels) != len(set(args.noise_levels)):
        parser.error('--noise-levels must be distinct')
    return args


def main():
    args = parse_args()
    config_path = args.config.resolve()
    checkpoint = args.checkpoint.resolve()
    data_root = args.data_root.resolve()
    output_dir = args.output_dir.resolve()
    noisy_root = (args.noisy_root or data_root / 'examples/pointclouds/test').resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if output_dir.exists():
        raise FileExistsError(f'Choose a new --output-dir: {output_dir}')
    with config_path.open(encoding='utf-8') as stream:
        base_config = yaml.safe_load(stream)
    dataset_base = base_config['dataset']['test']['_base_']
    dataset_path = REPO_ROOT / dataset_base
    with dataset_path.open(encoding='utf-8') as stream:
        base_dataset = yaml.safe_load(stream)
    mesh_root = data_root / 'PUNet/meshes'
    cases = []

    # PairedEvalDataset 默认取交集，此处先核对全部 20 个形状，避免缺数据时静默缩小测试集。
    for resolution in (10000, 50000):
        clean_dir = data_root / 'PUNet/pointclouds/test' / f'{resolution}_poisson'
        clean_names = {path.stem for path in clean_dir.glob('*.xyz')}
        if len(clean_names) != 20:
            raise ValueError(f'{clean_dir}: expected 20 clean clouds, got {len(clean_names)}')
        for noise in args.noise_levels:
            noisy_dir = noisy_root / f'PUNet_{resolution}_poisson_{noise}'
            noisy_names = {path.stem for path in noisy_dir.glob('*.xyz')}
            if noisy_names != clean_names:
                raise ValueError(
                    f'{noisy_dir}: missing={sorted(clean_names - noisy_names)}, '
                    f'extra={sorted(noisy_names - clean_names)}')
            missing_meshes = sorted(
                name for name in clean_names if not (mesh_root / 'test' / f'{name}.off').is_file())
            if missing_meshes:
                raise FileNotFoundError(f'{mesh_root}: missing meshes {missing_meshes}')
            cases.append((resolution, noise, noisy_dir, clean_names))
            print(f'Checked {resolution} / {noise}: {len(clean_names)} clouds', flush=True)

    print(f'T={args.steps}, SOR={args.sor}, seed={args.seed}, '
          f'min_triangle_area={args.min_triangle_area}, checkpoint={checkpoint}', flush=True)
    if args.dry_run:
        print(f'Dry run passed: {len(cases)} conditions', flush=True)
        return

    output_dir.mkdir(parents=True)
    run_info = {
        'checkpoint': str(checkpoint),
        'checkpoint_bytes': checkpoint.stat().st_size,
        'config': str(config_path),
        'data_root': str(data_root),
        'noisy_root': str(noisy_root),
        'noise_levels': args.noise_levels,
        'steps': args.steps,
        'sor': args.sor,
        'seed': args.seed,
        'p2m_min_triangle_area': args.min_triangle_area,
        'p2m_definition': 'mesh unit-sphere normalized, bidirectional squared distances, x1e4',
        'expected_conditions': len(cases),
        'expected_clouds_per_condition': 20,
        'python': sys.executable,
    }
    with (output_dir / 'run_info.json').open('x', encoding='utf-8') as stream:
        json.dump(run_info, stream, indent=2)
    summary_rows = []
    for resolution, noise, noisy_dir, expected_names in cases:
        case_dir = output_dir / f'{resolution}_{noise}'
        case_dir.mkdir()
        metrics_csv = case_dir / 'per_cloud.csv'
        config = copy.deepcopy(base_config)
        dataset = copy.deepcopy(base_dataset)
        dataset.update({
            'ROOT': str(data_root),
            'DATASET': 'PUNet',
            'TEST_RESOLUTION': f'{resolution}_poisson',
            'TEST_NOISE': noise,
            'TEST_NOISY_DIR': noisy_dir.name,
            'TEST_NOISY_PATH': str(noisy_dir),
            'TEST_CLEAN_PATH': str(data_root / 'PUNet/pointclouds/test'),
            'TEST_MESH_ROOT': str(mesh_root),
        })
        config['dataset']['test']['_base_'] = dataset
        config['langevin']['num_steps'] = args.steps
        config['sor_enable'] = args.sor == 'on'
        config['test_p2m_min_triangle_area'] = args.min_triangle_area
        config['test_metrics_csv'] = str(metrics_csv)
        case_config = case_dir / 'config.yaml'
        with case_config.open('x', encoding='utf-8') as stream:
            yaml.safe_dump(config, stream, allow_unicode=True, sort_keys=False)
        # 输出名包含批次目录和测试条件，沿用 test() 已有的可视化输出路径。
        command = [
            sys.executable, str(REPO_ROOT / 'main.py'),
            '--test', '--config', str(case_config), '--ckpts', str(checkpoint),
            '--seed', str(args.seed), '--exp_name', f'{output_dir.name}_{resolution}_{noise}',
        ]
        log_path = case_dir / 'run.log'
        print(f'Running {resolution} / {noise}. Log: {log_path}', flush=True)
        with log_path.open('x', encoding='utf-8') as stream:
            result = subprocess.run(command, cwd=REPO_ROOT, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'Test exited with code {result.returncode}; see {log_path}')
        with metrics_csv.open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        names = [row['cloud'] for row in rows]
        if len(names) != 20 or set(names) != expected_names:
            raise RuntimeError(f'Incomplete results in {metrics_csv}: {len(names)}/20 clouds')
        if any(float(row['p2m_min_triangle_area']) != args.min_triangle_area for row in rows):
            raise RuntimeError(f'Unexpected P2M threshold in {metrics_csv}')
        cd_values = [float(row['cd_x1e4']) for row in rows]
        p2m_values = [float(row['p2m_x1e4']) for row in rows]
        if not all(math.isfinite(value) for value in cd_values + p2m_values):
            raise RuntimeError(f'Non-finite metrics in {metrics_csv}')
        summary_rows.append({
            'resolution': resolution, 'noise': noise, 'n_clouds': len(rows),
            'steps': args.steps, 'sor': args.sor, 'seed': args.seed,
            'p2m_min_triangle_area': args.min_triangle_area,
            'mean_cd_x1e4': statistics.mean(cd_values),
            'mean_p2m_x1e4': statistics.mean(p2m_values),
        })
        with (output_dir / 'summary.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0]))
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f'Completed {resolution} / {noise}: '
              f'CD={summary_rows[-1]["mean_cd_x1e4"]:.6f}, '
              f'P2M={summary_rows[-1]["mean_p2m_x1e4"]:.6f}', flush=True)
    print(f'Completed all {len(cases)} conditions. Summary: {output_dir / "summary.csv"}')


if __name__ == '__main__':
    main()

