"""重算已保存 XYZ 的 CD，以及 min_triangle_area=0.0/0.005 的双向 P2M。

输入目录为 visualiza-result10k-1[_cov|_lap|_pcnet]/denoise-result/txt 等。
CD 按干净点云归一化，P2M 按参考 mesh 归一化，三项指标均乘 1e4。
按保存坐标直接评测，输出 per_cloud.csv、summary.csv 和 run_info.json。
"""

import argparse
import csv
import json
import math
from pathlib import Path
import re
import statistics
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
RESULT_PATTERN = re.compile(
    r'visualiza-result(?P<resolution>10|50)k-(?P<percent>\d+(?:\.\d+)?)'
    r'(?P<suffix>_cov|_lap|_pcnet)?')
FAMILIES = {
    '': ('PUNet', 'gaussian'),
    '_cov': ('PUNet', 'anisotropic_gaussian'),
    '_lap': ('PUNet', 'laplace'),
    '_pcnet': ('PCNet', 'gaussian'),
}
METRICS = ['cd_x1e4', 'p2m_area_0_x1e4', 'p2m_area_0_005_x1e4']
CONDITION_FIELDS = ['dataset', 'noise_family', 'resolution', 'noise']


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pred-root', type=Path, default=REPO_ROOT /
                        'experiments/ablation/base-pointgpt/test_baseline_L')
    parser.add_argument('--punet-root', type=Path, default=REPO_ROOT / 'data/ScoreDenoise/PUNet',
                        help='其下包含 pointclouds/test/<resolution>_poisson 和 meshes/test')
    parser.add_argument('--pcnet-root', type=Path, default=REPO_ROOT / 'data/PCNet')
    parser.add_argument('--output-dir', type=Path, required=True, help='新建评测结果目录')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--dry-run', action='store_true', help='只核对全部条件和文件名配对')
    return parser.parse_args()


def discover_cases(pred_root, punet_root, pcnet_root):
    if not pred_root.is_dir():
        raise FileNotFoundError(pred_root)
    cases = []
    for directory in sorted(pred_root.glob('visualiza-result*')):
        match = RESULT_PATTERN.fullmatch(directory.name)
        if not match or not directory.is_dir():
            raise ValueError(f'Unrecognized result directory: {directory}')
        dataset, family = FAMILIES[match['suffix'] or '']
        resolution = int(match['resolution']) * 1000
        reference_root = pcnet_root if dataset == 'PCNet' else punet_root
        clean_dir = reference_root / 'pointclouds/test' / f'{resolution}_poisson'
        mesh_dir = reference_root / 'meshes/test'
        pred_dir = directory / 'denoise-result/txt'
        expected_count = 10 if dataset == 'PCNet' else 20
        clean_names = {path.stem for path in clean_dir.glob('*.xyz')}
        pred_names = {path.stem for path in pred_dir.glob('*.xyz')}
        if len(clean_names) != expected_count:
            raise ValueError(
                f'{clean_dir}: expected {expected_count} clean clouds, got {len(clean_names)}')
        if pred_names != clean_names:
            raise ValueError(
                f'{pred_dir}: missing={sorted(clean_names - pred_names)}, '
                f'extra={sorted(pred_names - clean_names)}')
        missing_meshes = sorted(
            name for name in clean_names if not (mesh_dir / f'{name}.off').is_file())
        if missing_meshes:
            raise FileNotFoundError(f'{mesh_dir}: missing meshes {missing_meshes}')
        cases.append({
            'dataset': dataset,
            'noise_family': family,
            'resolution': resolution,
            'noise': float(match['percent']) / 100.0,
            'pred_dir': pred_dir,
            'clean_dir': clean_dir,
            'mesh_dir': mesh_dir,
            'names': sorted(clean_names),
        })
    if not cases:
        raise ValueError(f'No saved prediction directories found in {pred_root}')
    return sorted(cases, key=lambda case: tuple(case[key] for key in CONDITION_FIELDS))


def load_points(path, device):
    import numpy as np
    import torch

    points = np.loadtxt(str(path), dtype=np.float32, ndmin=2)
    if not len(points) or points.shape[1] < 3 or not np.isfinite(points[:, :3]).all():
        raise ValueError(f'Invalid XYZ coordinates: {path}')
    return torch.from_numpy(points[:, :3].copy()).to(device)


def compute_metrics(pred, clean, mesh_path, cd_metric, device):
    import numpy as np
    import torch
    import trimesh
    from utils.p2m_loss import normalize_sphere, point_mesh_bidir_distance_single_unit_sphere

    _, center, scale = normalize_sphere(clean.unsqueeze(0))
    if not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError(f'Degenerate clean cloud paired with {mesh_path}')
    cd = cd_metric((pred.unsqueeze(0) - center) / scale,
                   (clean.unsqueeze(0) - center) / scale).item() * 1e4
    mesh = trimesh.load(str(mesh_path))
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
        raise ValueError(f'Invalid triangle mesh: {mesh_path}')
    verts = torch.from_numpy(mesh.vertices.astype(np.float32)).to(device)
    faces = torch.from_numpy(mesh.faces.astype(np.int64)).to(device)
    p2m_values = [
        point_mesh_bidir_distance_single_unit_sphere(
            pred, verts, faces, min_triangle_area=area).item() * 1e4
        for area in (0.0, 0.005)
    ]
    values = [cd, *p2m_values]
    if not all(math.isfinite(value) and value >= 0 for value in values):
        raise RuntimeError(f'Invalid metrics for {mesh_path}: {values}')
    return dict(zip(METRICS, values))


def evaluate_case(case, cd_metric, device):
    for name in case['names']:
        pred = load_points(case['pred_dir'] / f'{name}.xyz', device)
        clean = load_points(case['clean_dir'] / f'{name}.xyz', device)
        if len(clean) != case['resolution']:
            raise ValueError(f'{case["clean_dir"] / name}: unexpected clean point count {len(clean)}')
        mesh_path = case['mesh_dir'] / f'{name}.off'
        row = {key: case[key] for key in CONDITION_FIELDS}
        row.update(cloud=name, pred_points=len(pred), clean_points=len(clean))
        row.update(compute_metrics(pred, clean, mesh_path, cd_metric, device))
        yield row


def main():
    args = parse_args()
    pred_root = args.pred_root.resolve()
    punet_root = args.punet_root.resolve()
    pcnet_root = args.pcnet_root.resolve()
    output_dir = args.output_dir.resolve()
    cases = discover_cases(pred_root, punet_root, pcnet_root)
    for case in cases:
        print(f'Checked {case["dataset"]} {case["noise_family"]} '
              f'{case["resolution"]} / {case["noise"]}: {len(case["names"])} clouds', flush=True)
    cloud_count = sum(len(case['names']) for case in cases)
    print(f'Total: {len(cases)} conditions, {cloud_count} clouds', flush=True)
    if args.dry_run:
        return

    import torch
    from extensions.chamfer_dist import ChamferDistanceL2

    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('This evaluator uses the repository CUDA Chamfer implementation; select a CUDA device.')
    torch.cuda.set_device(device)
    cd_metric = ChamferDistanceL2().to(device)
    # 与前一次运行分开保存，已有结果目录会保留。
    output_dir.mkdir(parents=True, exist_ok=False)
    info = {
        'status': 'running',
        'pred_root': str(pred_root),
        'punet_root': str(punet_root),
        'pcnet_root': str(pcnet_root),
        'device': str(device),
        'gpu': torch.cuda.get_device_name(device),
        'torch': torch.__version__,
        'cuda': torch.version.cuda,
        'p2m_min_triangle_areas': [0.0, 0.005],
        'cd_definition': 'sum of bidirectional mean squared distances, clean-cloud unit sphere, x1e4',
        'p2m_definition': 'sum of bidirectional mean squared point/face distances, mesh unit sphere, x1e4',
        'prediction_coordinates': 'saved XYZ world coordinates, evaluated as stored',
        'expected_conditions': len(cases),
        'expected_clouds': cloud_count,
        'completed_conditions': 0,
        'completed_clouds': 0,
    }
    info_path = output_dir / 'run_info.json'
    info_path.write_text(json.dumps(info, indent=2), encoding='utf-8')
    per_cloud_fields = CONDITION_FIELDS + ['cloud', 'pred_points', 'clean_points'] + METRICS
    summary_fields = CONDITION_FIELDS + ['n_clouds'] + METRICS + ['pred_dir']
    try:
        with (output_dir / 'per_cloud.csv').open('x', newline='') as per_cloud_file, \
                (output_dir / 'summary.csv').open('x', newline='') as summary_file:
            per_cloud_writer = csv.DictWriter(per_cloud_file, fieldnames=per_cloud_fields)
            summary_writer = csv.DictWriter(summary_file, fieldnames=summary_fields)
            per_cloud_writer.writeheader()
            summary_writer.writeheader()
            with torch.inference_mode():
                for case in cases:
                    rows = []
                    for row in evaluate_case(case, cd_metric, device):
                        per_cloud_writer.writerow(row)
                        per_cloud_file.flush()
                        rows.append(row)
                        info['completed_clouds'] += 1
                        print(f'{case["dataset"]} {case["noise_family"]} '
                              f'{case["resolution"]} / {case["noise"]} {row["cloud"]}: '
                              f'CD={row[METRICS[0]]:.6f} '
                              f'P2M(0)={row[METRICS[1]]:.6f} '
                              f'P2M(0.005)={row[METRICS[2]]:.6f}', flush=True)
                    if len(rows) != len(case['names']):
                        raise RuntimeError(f'Incomplete results: {case["pred_dir"]}')
                    summary = {key: case[key] for key in CONDITION_FIELDS}
                    summary.update(n_clouds=len(rows), pred_dir=str(case['pred_dir']))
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

