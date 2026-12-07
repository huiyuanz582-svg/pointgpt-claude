"""重测完整 PointGPT 的 T=10 效率：仅 PUNet 10K 高斯 1%/2%/3%。

在原有 CUDA 推理环境、项目根目录运行：
    CUDA_VISIBLE_DEVICES=0 python tools/benchmark_t10_efficiency.py --device cuda:0

固定协议：SOR/表面投影关闭，FP32，整云 batch=1，patch_batch=2，CPU 8线程，
每场景独立进程，串行运行；2次整云预热，20云各重复3次，seed=0。
计时范围为 GPU 已归一化整云 -> GPU 去噪整云，含 FPS/KNN/分块/10步/融合；
排除外部归一化、H2D/D2H、I/O、随机种子设置、校验和指标计算。
CD、P2M(area=0)、P2M(area=0.005) 在该场景全部计时结束后计算，使用首轮输出。
只保留CPU内存中的预测，不保存XYZ/PLY/NPZ，不改训练或普通测试代码。

输出：summary.csv（3场景）、overall.csv（等权汇总），每场景的 timing_runs.csv
（60次计时）和 per_cloud.csv（20云质量/效率），以及配置/环境/哈希/源码快照。
耗时为整云全部10步的平均时间；吞吐=总云数/总耗时；显存取allocated峰值的最大值。
默认输出到 experiments/efficiency/t10_punet10k_<时间>_<进程号>，不覆盖已有目录。
使用物理GPU0：当前原生runner的显存保护固定检查GPU0。使用native CUDA allocator。
"""

import argparse
import copy
import csv
from datetime import datetime
import gc
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import statistics
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))
NOISES = (0.01, 0.02, 0.03)
METRICS = ('cd_x1e4', 'p2m_area_0_x1e4', 'p2m_area_0_005_x1e4')
# Keep the normal PointGPT inference configuration used by the iteration sweep.
# Matching baseline measurement boundaries does not require equal patch batches.
INFERENCE = dict(patch_size=1024, seed_ratio=3, patch_batch=2,
                 num_steps=10, step_size=0.3, decay=0.95, fuse_tau_ratio=0.5)
SETTINGS = dict(seed=0, repeats=3, warmup=2, cpu_threads=8, whole_cloud_batch=1,
                precision='float32, no autocast', sor=False, surface_projection=False,
                quality_repeat=0, save_xyz=False,
                timing_scope='GPU-resident normalized noisy cloud -> GPU denoised cloud; '
                             'native FPS/KNN/patches/10-step rollout/fusion',
                timing_excludes='loading/normalization/denormalization/external H2D-D2H/'
                                'quality metrics/file I-O/logging/seeding/finite checks',
                timing_clock='perf_counter_ns with CUDA synchronization before and after',
                throughput_scope='serial input clouds or input points / summed measured intervals',
                memory_scope='max_memory_allocated including one resident model and input; '
                             'max_memory_reserved reported separately; excludes metrics',
                cache_policy='benchmark calls empty_cache once before warmup, never between '
                             'measured clouds/repeats; native inference memory guards remain unchanged')
TIMING_FIELDS = ('cloud', 'repeat', 'input_points', 'output_points', 'latency_s',
                 'allocated_before_bytes', 'peak_allocated_bytes', 'peak_reserved_bytes')


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
                         encoding='utf-8')
    temporary.replace(path)


def write_csv(path, rows):
    if not rows:
        raise ValueError(f'No rows for {path}')
    with path.open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def source_paths():
    # Capture the native inference path; do not replace its internal memory checks.
    paths = [Path(__file__).resolve(), ROOT / 'tools/runner_finetune.py',
             ROOT / 'tools/builder.py', ROOT / 'tools/denoise_metrics.py',
             ROOT / 'utils/misc.py', ROOT / 'utils/p2m_loss.py', ROOT / 'utils/registry.py']
    paths.extend(sorted((ROOT / 'models').glob('*.py')))
    paths.extend(sorted((ROOT / 'extensions/chamfer_dist').glob('*.py')))
    return sorted(set(paths))


def prepare_plan(args):
    import yaml

    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is not None and visible.split(',')[0].strip() != '0':
        raise ValueError('Native runner monitors physical GPU0; use CUDA_VISIBLE_DEVICES=0 and --device cuda:0')
    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    archived_config = checkpoint.with_name('config.yaml')
    config_path = (args.config.expanduser().resolve() if args.config else
                   archived_config if archived_config.is_file() else
                   ROOT / 'cfgs/PointGPT-L/finetune_scoredenoise.yaml')
    config = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    if not isinstance(config, dict) or not isinstance(config.get('model'), dict):
        raise ValueError(f'Missing model configuration: {config_path}')
    config = copy.deepcopy(config)
    ablation = config.get('ablation', {})
    for flag in ('causal_attn', 'decoder_random_init', 'fc_decoder', 'fusion_uniform', 'no_loss_weight'):
        if ablation.get(flag, config['model'].get('abl_' + flag, False)):
            raise ValueError(f'Expected full model, but ablation.{flag} is enabled')
    config.update(sor_enable=False, surface_projection={'enable': False},
                  test_patch_batch=INFERENCE['patch_batch'], npoints=1024, cpu_threads=8, fuse_tau_ratio=0.5,
                  langevin={key: INFERENCE[key] for key in ('num_steps', 'step_size', 'decay')})
    data = args.data_root.expanduser().resolve()
    clean_dir = data / 'ScoreDenoise/PUNet/pointclouds/test/10000_poisson'
    mesh_dir = data / 'ScoreDenoise/PUNet/meshes/test'
    names = sorted(path.stem for path in clean_dir.glob('*.xyz'))
    if len(names) != 20:
        raise ValueError(f'{clean_dir}: expected exactly 20 clean clouds, got {len(names)}')
    scenes = []
    for noise in NOISES:
        noisy_dir = data / 'ScoreDenoise/examples/pointclouds/test' / f'PUNet_10000_poisson_{noise}'
        if {path.stem for path in noisy_dir.glob('*.xyz')} != set(names):
            raise ValueError(f'{noisy_dir}: noisy/clean cloud names must match exactly')
        files = []
        for name in names:
            pair = dict(cloud=name, noisy=str(noisy_dir / f'{name}.xyz'),
                        clean=str(clean_dir / f'{name}.xyz'), mesh=str(mesh_dir / f'{name}.off'))
            pair['sha256'] = {key: sha256(Path(pair[key])) for key in ('noisy', 'clean', 'mesh')}
            files.append(pair)
        scenes.append(dict(condition=f'10000_{noise}', noise=noise, files=files))
    checkpoint_stat = checkpoint.stat()
    return dict(schema_version=1, method='PointGPT', steps=10, dataset='PUNet',
                resolution=10000, noise_family='gaussian', settings=SETTINGS,
                inference=INFERENCE, device=args.device, checkpoint=str(checkpoint),
                checkpoint_sha256=sha256(checkpoint), checkpoint_bytes=checkpoint_stat.st_size,
                checkpoint_mtime_ns=checkpoint_stat.st_mtime_ns,
                config_source=str(config_path), config_sha256=sha256(config_path),
                config_source_kind='checkpoint_archive' if config_path == archived_config else 'explicit_or_repository',
                effective_config=config, scenes=scenes,
                source_sha256={path.relative_to(ROOT).as_posix(): sha256(path) for path in source_paths()})


def summarize(timings, quality, noise):
    clouds = {(row['noise'], row['cloud']) for row in quality}
    pairs = {(row['noise'], row['cloud'], row['repeat']) for row in timings}
    expected = {(n, name, repeat) for n, name in clouds for repeat in range(3)}
    if len(quality) != len(clouds) or len(timings) != len(pairs) or pairs != expected:
        raise ValueError('Incomplete or duplicate cloud/repeat records')
    times = [row['latency_s'] for row in timings]
    if not times or not all(math.isfinite(value) and value > 0 for value in times):
        raise ValueError('Invalid timing values')
    total = math.fsum(times)
    round_means = [statistics.mean(r['latency_s'] for r in timings if r['repeat'] == repeat)
                   for repeat in range(3)]
    result = dict(method='PointGPT', dataset='PUNet', resolution=10000, noise_family='gaussian',
                  noise=noise, steps=10, patch_batch=INFERENCE['patch_batch'], sor=False, warmup=2, repeats=3,
                  n_clouds=len(quality), timing_observations=len(timings),
                  **{'mean_' + key: statistics.mean(row[key] for row in quality) for key in METRICS},
                  mean_latency_s=total / len(times), median_latency_s=statistics.median(times),
                  latency_std_s=statistics.pstdev(times), round_mean_std_s=statistics.pstdev(round_means),
                  clouds_per_s=len(times) / total,
                  input_points_per_s=sum(row['input_points'] for row in timings) / total,
                  max_peak_allocated_gib=max(row['peak_allocated_bytes'] for row in timings) / 2**30,
                  max_peak_reserved_gib=max(row['peak_reserved_bytes'] for row in timings) / 2**30)
    return result


def worker(plan_path, scene_index):
    plan = read_json(plan_path)
    for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[variable] = '8'
    os.environ['MPLBACKEND'] = 'Agg'
    for variable in ('PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_ALLOC_CONF'):
        if 'backend:cudamallocasync' in ''.join(os.environ.get(variable, '').lower().split()):
            raise RuntimeError('Baseline protocol requires the native CUDA allocator; remove backend:cudaMallocAsync')
    # Imports and all setup are outside measurement. Parent never imports torch.
    import numpy as np
    import torch
    from easydict import EasyDict
    from tools import builder
    from tools.runner_finetune import patch_based_denoise
    from denoise_metrics import compute_metrics, load_points
    from utils.p2m_loss import normalize_sphere

    if {path.relative_to(ROOT).as_posix(): sha256(path) for path in source_paths()} != plan['source_sha256']:
        raise ValueError('Source changed after the run was planned')
    device = torch.device(plan['device'])
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('Run this benchmark in the original CUDA inference environment')
    torch.cuda.set_device(device)
    allocator_getter = getattr(torch.cuda, 'get_allocator_backend', None)
    if allocator_getter is None:
        allocator_getter = getattr(torch.cuda.memory, 'get_allocator_backend', None)
    allocator_backend = allocator_getter() if allocator_getter else 'not exposed; async environment rejected'
    if allocator_getter and allocator_backend != 'native':
        raise RuntimeError(f'Baseline protocol requires native CUDA allocator, got {allocator_backend}')
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True

    def seed():
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)

    seed()
    checkpoint = Path(plan['checkpoint'])
    stat = checkpoint.stat()
    if stat.st_size != plan['checkpoint_bytes'] or stat.st_mtime_ns != plan['checkpoint_mtime_ns']:
        raise ValueError('Checkpoint changed after the run was planned')
    load_options = {'map_location': 'cpu'}
    if 'weights_only' in inspect.signature(torch.load).parameters:
        load_options['weights_only'] = False
    saved = torch.load(str(checkpoint), **load_options)
    if saved.get('distillation') is not None:
        raise ValueError('Expected original model, but checkpoint is a distilled student')
    weights = saved.get('model') if saved.get('model') is not None else saved.get('base_model')
    if weights is None:
        raise ValueError('Checkpoint has neither model nor base_model state')
    weights = {key.replace('module.', ''): value for key, value in weights.items()}
    config = EasyDict(copy.deepcopy(plan['effective_config']))
    builder.inject_ablation(config)
    model = builder.model_builder(config.model)
    model.load_state_dict(weights, strict=True)
    checkpoint_epoch = saved.get('epoch')
    del weights, saved
    gc.collect()
    fraction = float(config.get('gpu_mem_fraction', 0))
    if 0 < fraction <= 1:
        torch.cuda.set_per_process_memory_fraction(fraction, device)
    model = model.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
    scene = plan['scenes'][scene_index]
    output = plan_path.parent / scene['condition']
    output.mkdir(exist_ok=False)
    clouds = []
    for files in scene['files']:
        for key in ('noisy', 'clean', 'mesh'):
            if sha256(Path(files[key])) != files['sha256'][key]:
                raise ValueError(f'Input changed: {files[key]}')
        clean = load_points(Path(files['clean']), 'cpu')
        noisy = load_points(Path(files['noisy']), 'cpu')
        if tuple(clean.shape) != (10000, 3) or noisy.shape != clean.shape:
            raise ValueError(f'Expected 10,000 XYZ points: {files["cloud"]}')
        _, center, scale = normalize_sphere(clean.unsqueeze(0))
        if not bool(torch.isfinite(scale).all()) or bool((scale <= 0).any()):
            raise ValueError(f'Degenerate clean cloud: {files["cloud"]}')
        clouds.append(dict(cloud=files['cloud'], noisy=((noisy - center[0]) / scale[0]).contiguous(),
                           clean=clean, center=center[0], scale=scale[0], mesh=files['mesh']))
    del noisy, clean, center, scale

    properties = torch.cuda.get_device_properties(device)
    manifest = dict(condition=scene['condition'], noise=scene['noise'], checkpoint_epoch=checkpoint_epoch,
                    checkpoint_sha256=plan['checkpoint_sha256'], parameters=sum(p.numel() for p in model.parameters()),
                    inference=plan['inference'], settings=plan['settings'], files=scene['files'],
                    gpu_memory_fraction=fraction,
                    environment=dict(gpu_name=properties.name, gpu_total_bytes=properties.total_memory,
                                     torch=str(torch.__version__), cuda=torch.version.cuda,
                                     cudnn=torch.backends.cudnn.version(), python=platform.python_version(),
                                     platform=platform.platform(), cpu_threads=torch.get_num_threads(),
                                     cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                                     allocator_config=os.environ.get('PYTORCH_CUDA_ALLOC_CONF'),
                                     allocator_backend=allocator_backend,
                                     cudnn_benchmark=False, cudnn_deterministic=False,
                                     matmul_tf32=False, cudnn_tf32=True),
                    quality_protocol=dict(cd='clean-GT unit sphere, bidirectional squared mean sum x1e4',
                                          p2m='mesh unit sphere, bidirectional point-face squared mean sum x1e4',
                                          min_triangle_areas=[0.0, 0.005], prediction_repeat=0))
    write_json(output / 'manifest.json', manifest)

    def infer(noisy):
        try:
            return patch_based_denoise(model, noisy, scene['noise'], **plan['inference'])
        except SystemExit as error:
            # The existing runner exits(0) on memory pressure; never mark that as success.
            raise RuntimeError('Native patch inference stopped early; benchmark is incomplete') from error

    def validate(prediction, noisy):
        if prediction.shape != noisy.shape or not bool(torch.isfinite(prediction).all()):
            raise ValueError('Invalid prediction or changed output point count')

    timings, predictions = [], {}
    with torch.no_grad():
        torch.cuda.empty_cache()
        warm_input = clouds[0]['noisy'].to(device)
        for _ in range(2):
            warm_output = infer(warm_input)
            torch.cuda.synchronize(device)
            validate(warm_output, warm_input)
            del warm_output
        del warm_input
        with (output / 'timing_runs.csv').open('x', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=('noise',) + TIMING_FIELDS)
            writer.writeheader()
            for repeat in range(3):
                seed()
                for cloud in clouds:
                    noisy = cloud['noisy'].to(device)
                    torch.cuda.synchronize(device)
                    allocated_before = torch.cuda.memory_allocated(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    start = time.perf_counter_ns()
                    prediction = infer(noisy)
                    torch.cuda.synchronize(device)
                    elapsed = (time.perf_counter_ns() - start) / 1e9
                    peak_allocated = torch.cuda.max_memory_allocated(device)
                    peak_reserved = torch.cuda.max_memory_reserved(device)
                    validate(prediction, noisy)
                    row = dict(noise=scene['noise'], cloud=cloud['cloud'], repeat=repeat,
                               input_points=len(noisy), output_points=len(prediction), latency_s=elapsed,
                               allocated_before_bytes=allocated_before, peak_allocated_bytes=peak_allocated,
                               peak_reserved_bytes=peak_reserved)
                    timings.append(row)
                    writer.writerow(row)
                    handle.flush()
                    if repeat == 0:
                        predictions[cloud['cloud']] = prediction.detach().cpu()
                    # Do not let the previous GPU output survive into the next infer call.
                    del prediction, noisy
                    print(f'[{scene["condition"]}] repeat={repeat + 1}/3 {cloud["cloud"]}: {elapsed:.6f}s', flush=True)

        # No quality tensors/mesh allocations existed during any measured inference.
        from extensions.chamfer_dist import ChamferDistanceL2
        cd_metric = ChamferDistanceL2().to(device)
        quality = []
        for cloud in clouds:
            name = cloud['cloud']
            pred = predictions[name].to(device) * cloud['scale'].to(device) + cloud['center'].to(device)
            clean = cloud['clean'].to(device)
            values = compute_metrics(pred, clean, Path(cloud['mesh']), cd_metric, device)
            rows = [row for row in timings if row['cloud'] == name]
            quality.append(dict(noise=scene['noise'], cloud=name, **values,
                                mean_latency_s=statistics.mean(row['latency_s'] for row in rows),
                                latency_std_s=statistics.pstdev(row['latency_s'] for row in rows),
                                max_peak_allocated_gib=max(row['peak_allocated_bytes'] for row in rows) / 2**30,
                                max_peak_reserved_gib=max(row['peak_reserved_bytes'] for row in rows) / 2**30))
            del pred, clean
            print(f'[{scene["condition"]}] metrics {name}: {values}', flush=True)
    summary = summarize(timings, quality, scene['noise'])
    write_csv(output / 'per_cloud.csv', quality)
    write_csv(output / 'summary.csv', [summary])
    write_json(output / 'summary.json', dict(complete=True, **summary))


def read_numeric_csv(path, text_fields):
    with path.open(encoding='utf-8', newline='') as handle:
        return [{key: value if key in text_fields else float(value) for key, value in row.items()}
                for row in csv.DictReader(handle)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'experiments/L_consistency_plus/ckpt-best.pth')
    parser.add_argument('--config', type=Path, help='默认优先使用 checkpoint 同目录的 config.yaml')
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data')
    parser.add_argument('--output-dir', type=Path, help='新目录；省略则自动使用时间戳目录')
    parser.add_argument('--device', choices=('cuda:0',), default='cuda:0',
                        help='当前原生runner的显存保护固定检查物理GPU0')
    parser.add_argument('--worker-plan', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--scene-index', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.worker_plan is not None:
        worker(args.worker_plan.resolve(), args.scene_index)
        return
    output = (args.output_dir.expanduser().resolve() if args.output_dir else
              ROOT / 'experiments/efficiency' / f't10_punet10k_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}')
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    plan = prepare_plan(args)
    output.mkdir(parents=True, exist_ok=False)
    plan_path = output / 'plan.json'
    write_json(plan_path, plan)
    for relative in plan['source_sha256']:
        destination = output / 'source' / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, destination)
    write_json(output / 'effective_config.json', plan['effective_config'])
    info = dict(status='running', expected_conditions=3, completed_conditions=0,
                steps=10, expected_timing_observations=180, save_xyz=False)
    info_path = output / 'run_info.json'
    write_json(info_path, info)
    print(f'Output: {output}\nPUNet 10K, Gaussian 1%/2%/3%, T=10, '
          f'patch_batch={plan["inference"]["patch_batch"]}, SOR off; '
          '2 warmups, 3 repeats/cloud; no XYZ.', flush=True)
    try:
        summaries, all_timings, all_quality = [], [], []
        for index, scene in enumerate(plan['scenes']):
            info['active_condition'] = scene['condition']
            write_json(info_path, info)
            subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()),
                            '--worker-plan', str(plan_path), '--scene-index', str(index)],
                           cwd=str(ROOT), check=True)
            folder = output / scene['condition']
            saved = read_json(folder / 'summary.json')
            if not saved.pop('complete', False) or saved['timing_observations'] != 60 or saved['n_clouds'] != 20:
                raise RuntimeError(f'Incomplete scene: {scene["condition"]}')
            summaries.append(saved)
            all_timings.extend(read_numeric_csv(folder / 'timing_runs.csv', {'cloud'}))
            all_quality.extend(read_numeric_csv(folder / 'per_cloud.csv', {'cloud'}))
            info['completed_conditions'] += 1
            write_json(info_path, info)
        overall = summarize(all_timings, all_quality, '1%/2%/3%')
        if overall['timing_observations'] != 180 or overall['n_clouds'] != 60:
            raise RuntimeError('Incomplete three-scene benchmark')
        write_csv(output / 'summary.csv', summaries)
        write_csv(output / 'overall.csv', [overall])
        info.update(status='complete', timing_observations=180, completed_clouds=60)
        info.pop('active_condition', None)
        print(f'Complete. Summary: {output / "summary.csv"}\nOverall: {output / "overall.csv"}', flush=True)
    except BaseException as error:
        info.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        write_json(info_path, info)


if __name__ == '__main__':
    main()
