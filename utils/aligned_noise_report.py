"""Validate and summarize the aligned PUNet suite from archived records only."""

from itertools import product
import math
from pathlib import Path, PureWindowsPath
import re
from statistics import mean, pstdev
from tempfile import TemporaryDirectory

from utils.denoise_benchmark_report import read_csv, write_csv, write_json
from utils.noise_calibration import ABD_SCENES, CLOUDS, MODELS, PROTOCOL
from utils.teacher4_generalization import validate_result as read_scene


EPOCHS = dict(teacher_10=95, teacher_4=95, student_baseline=6, student_local_endpoint=1)
FIELDS = ('cd_x1e4', 'p2m_x1e4', 'score', 'latency_mean_seconds', 'latency_std_seconds',
          'clouds_per_second', 'points_per_second', 'peak_allocated_gib', 'peak_reserved_gib',
          'speedup_vs_teacher10')
SHA256 = re.compile('[0-9a-f]{64}')


def _check_config(config, job):
    data = config['dataset']['_base_']
    expected = dict(TEST_NOISE=job['noise'], TEST_RESOLUTION=f'{job["points"]}_poisson',
                    TEST_NOISY_PATH=job['noisy_dir'], TEST_CLEAN_PATH=job['clean_root'],
                    TEST_MESH_ROOT=job['mesh_root'])
    # The worker rewrites TEST_NOISY_DIR, but the paired loader uses TEST_NOISY_PATH.
    if (any(not value or data.get(k) != value for k, value in expected.items())
            or config.get('sor_enable') is not False or config['surface_projection']['enable']
            or config.get('test_patch_batch') != 1):
        raise ValueError(f'Unexpected input, sigma or postprocessing for {job["condition"]}')


def validate_plan(plan):
    """Require all four frozen variants on exactly the same 24 timed scenes."""
    settings = plan['settings']
    required = dict(seed=0, repeats=3, warmup=2, quality_repeat=0, vote_times=1, patch_batch=1,
                    precision='float32, no autocast', teacher_step_size=0.3, teacher_decay=0.95,
                    student_steps=4, student_teacher_nodes=[0, 2, 5, 7, 10], student_eta=1.0,
                    student_decay=[0.95 ** gap for gap in (2, 3, 2, 3)], **PROTOCOL)
    if (plan.get('benchmark_mode') != 'aligned_noise' or plan.get('schema_version') != 1
            or any(settings.get(k) != value for k, value in required.items())
            or 'factors' in settings or 'reused_jobs' in plan
            or settings['device'] < 0 or settings['cpu_threads'] < 1):
        raise ValueError('Expected the aligned noise quality and timing protocol')
    variants = {v['id']: v for v in plan['variants']}
    if (len(plan['variants']) != len(MODELS)
            or {k: (v['kind'], v['steps']) for k, v in variants.items()} != MODELS
            or any(not SHA256.fullmatch(v['checkpoint_sha256']) for v in variants.values())
            or any(variants['teacher_10'][key] != variants['teacher_4'][key]
                   for key in ('checkpoint', 'checkpoint_sha256'))
            or len({v['checkpoint_sha256'] for v in variants.values()}) != 3):
        raise ValueError('Expected a shared teacher checkpoint and two distinct student checkpoints')
    remaining = set(product(ABD_SCENES, MODELS))
    reference = {}
    for job in plan['jobs']:
        scene = job['dataset'], job['points'], job['noise']
        model = job['variant']['id']
        if (scene, model) not in remaining or job['variant'] != variants[model]:
            raise ValueError(f'Duplicate or unexpected model/scene: {model} {scene}')
        remaining.remove((scene, model))
        if (job['condition'] != f'{scene[0]}__{scene[1]}_poisson_{scene[2]:g}'
                or 'calibration' in job or job['measure_efficiency'] is not True
                or any(job.get(k) is not False for k in ('evaluate_sor_both', 'measure_sor_efficiency', 'save_xyz'))
                or job['expected_clouds'] != CLOUDS or len(job['expected_names']) != CLOUDS
                or job['expected_names'] != sorted(set(job['expected_names']))
                or len(job['input_files_sha256']) != 3 * CLOUDS
                or any(not SHA256.fullmatch(h) for h in job['input_files_sha256'].values())):
            raise ValueError(f'Invalid aligned noise job: {model} {scene}')
        _check_config(job['config'], job)
        fixed = {k: v for k, v in job.items() if k != 'variant'}
        if reference.setdefault(scene, fixed) != fixed:
            raise ValueError(f'Inputs or configuration differ across models: {scene}')
    if remaining:
        raise ValueError(f'Missing {len(remaining)} aligned noise jobs')


def validate_result(root, job, settings):
    """Also used on resume. The shared reader recomputes metrics and all timing statistics."""
    result = read_scene(Path(root), job, settings)
    _, manifest, quality, timing = result
    variant, condition = job['variant'], job['condition']
    output = Path(root) / variant['id'] / condition
    _check_config(manifest['config'], job)
    protocol = manifest['quality_protocol']
    if (any(protocol.get(k) != v for k, v in PROTOCOL.items()) or 'sor_comparison' in protocol
            or any(output.glob('*_sor.*')) or protocol['mesh_root'] != job['mesh_root']
            or manifest['checkpoint_epoch'] != EPOCHS[variant['id']] or manifest['parameters'] <= 0
            or manifest['config']['model'] != job['config']['model']):
        raise ValueError(f'Weight, metric or postprocessing mismatch: {output}')
    env = manifest['environment']
    if (env['precision'] != 'float32_no_autocast' or env['cpu_threads'] != settings['cpu_threads']
            or not all(env.get(k) for k in ('gpu_name', 'torch', 'cuda', 'pytorch3d'))
            or manifest['gpu_memory_limit']['device'] != f'cuda:{settings["device"]}'):
        raise ValueError(f'Unexpected execution environment: {output}')
    # Work with both Linux and Windows path strings without opening any original input.
    meshes = {PureWindowsPath(path).stem: digest for path, digest in job['input_files_sha256'].items()
              if path.endswith('.off')}
    if (manifest['mesh_sha256'] != meshes
            or any(not SHA256.fullmatch(h) for h in manifest['input_sha256'].values())):
        raise ValueError(f'Invalid mesh or normalized input fingerprints: {output}')
    if ([r['name'] for r in quality] != job['expected_names']
            or any(float(r['sigma0']) != job['noise'] or 'calibration' in r for r in quality)
            or [(int(r['repeat']), r['name']) for r in timing] !=
            list(product(range(settings['repeats']), job['expected_names']))):
        raise ValueError(f'Unexpected sigma0, cloud order or timing sequence: {output}')
    return result


def _read_strength(root):
    rows = read_csv(root / 'audit' / 'strength_summary.csv')
    by_scene = {}
    tolerance = 1e-12
    for row in rows:
        scene = row['dataset'], int(row['points']), float(row['noise'])
        condition = row['condition']
        effective, ratio = float(row['sigma_eff_mean']), float(row['sigma_ratio_mean'])
        low, high = float(row['sigma_ratio_min']), float(row['sigma_ratio_max'])
        if (scene not in ABD_SCENES or condition in by_scene or row['passed'] != 'True'
                or int(row['clouds']) != CLOUDS or int(row['failed_clouds']) != 0 or row['flags']
                or condition != f'{scene[0]}__{scene[1]}_poisson_{scene[2]:g}'
                or not 0.99 - tolerance <= ratio <= 1.01 + tolerance
                or not 0.95 - tolerance <= low <= high <= 1.05 + tolerance
                or not low - tolerance <= ratio <= high + tolerance
                or not math.isfinite(effective) or effective <= 0
                or not math.isclose(effective / scene[2], ratio, rel_tol=1e-8)):
            raise ValueError(f'Invalid or duplicate strength summary: {condition}')
        by_scene[condition] = dict(sigma_eff_mean=effective, sigma_ratio_mean=ratio)
    if len(by_scene) != len(ABD_SCENES):
        raise ValueError('Incomplete strength summary')
    return by_scene


def _readme(model_means):
    lines = ['# PUNet 自建等强度噪声评估', '',
             '24 个场景，每场景 20 朵点云。四个模型都按标称值推理，初始 σ₀ = s。'
             '实测强度与标称值之比见 audit/strength_summary.csv。', '',
             '下表对 24 个场景等权平均。CD 与双向 P2M 均已乘 10⁴，越低越好。'
             'P2M 的 min_triangle_area 为 0.0。关闭 SOR 与表面投影。'
             '加速比先用同场景教师 10 步的平均耗时除以当前模型平均耗时，再求场景均值。', '',
             '| 模型 | CD | P2M | 秒/云 | 平均加速比 |', '|---|---:|---:|---:|---:|']
    for variant, stats in model_means.items():
        lines.append(f'| {variant} | {stats["cd_x1e4"]:.6f} | {stats["p2m_x1e4"]:.6f} | '
                     f'{stats["latency_mean_seconds"]:.6f} | {stats["speedup_vs_teacher10"]:.3f}× |')
    lines.extend(['', '## 复核口径', '',
                  '- summary.csv 按任务汇总，comparison.csv 按场景并列四个模型。'
                  '每项任务先用首云预热 2 次，随后计时 3 轮，每轮重置种子。'
                  '每项的耗时标准差取 60 次观测的总体标准差。吞吐按总云数或总点数除以总耗时。',
                  '- per_cloud.csv 记录首轮预测的质量和逐云输入指纹。timing_runs.csv 保留各轮原始计时。'
                  '从 GPU 输入到 GPU 输出，两端同步，含分块、网络及融合，排除文件读写、外部传输和指标计算。'
                  '显存峰值按 PyTorch 分配器的 allocated 与 reserved 分列，单位 GiB。'])
    return '\n'.join(lines) + '\n'


def build_report(root, plan):
    """Join verified strength, quality and speed for every scene before writing any tables."""
    root = Path(root)
    validate_plan(plan)
    strengths = _read_strength(root)
    rows, per_cloud, timings = [], [], []
    fingerprints, parameters, comparisons, teacher_ms = {}, {}, {}, {}
    environment = None
    for job in plan['jobs']:
        stats, manifest, quality, timing = validate_result(root, job, plan['settings'])
        variant, condition = job['variant'], job['condition']
        pair = manifest['input_sha256'], manifest['mesh_sha256']
        if fingerprints.setdefault(condition, pair) != pair:
            raise ValueError(f'Loaded inputs differ across models: {condition}')
        if environment is not None and environment != manifest['environment']:
            raise ValueError('Hardware, software or precision changed between jobs')
        environment = manifest['environment']
        if parameters.setdefault(variant['checkpoint_sha256'], manifest['parameters']) != manifest['parameters']:
            raise ValueError('Parameter count changed for the same checkpoint')
        base = dict(dataset=job['dataset'], condition=condition, points=job['points'],
                    noise=job['noise'], **strengths[condition])
        comparisons.setdefault(condition, dict(base, clouds=stats['clouds']))
        identity = dict(base, variant=variant['id'], steps=variant['steps'])
        row = dict(identity, sigma0=job['noise'], checkpoint_sha256=variant['checkpoint_sha256'],
                   checkpoint_epoch=manifest['checkpoint_epoch'], parameters=manifest['parameters'],
                   parameters_m=manifest['parameters'] / 1e6, timing_scope='whole_cloud_inference',
                   latency_mean_seconds=stats['latency_mean_ms'] / 1000,
                   latency_std_seconds=stats['latency_std_ms'] / 1000, **PROTOCOL)
        row.update({k: v for k, v in stats.items() if k not in ('complete', 'round_mean_ms')})
        rows.append(row)
        if variant['id'] == 'teacher_10':
            teacher_ms[condition] = stats['latency_mean_ms']
        for q in quality:
            name = q['name']
            ms = [float(t['latency_ms']) for t in timing if t['name'] == name]
            per_cloud.append(dict(identity, **q, latency_mean_ms=mean(ms), latency_repeat_std_ms=pstdev(ms),
                                  input_sha256=pair[0][name], mesh_sha256=pair[1][name]))
        timings.extend(dict(identity, sigma0=job['noise'], **t) for t in timing)
    for row in rows:
        row['speedup_vs_teacher10'] = teacher_ms[row['condition']] / row['latency_mean_ms']
        for key in FIELDS:
            comparisons[row['condition']][f'{row["variant"]}_{key}'] = row[key]
    model_means = {
        model: {key: mean(r[key] for r in rows if r['variant'] == model)
                for key in ('cd_x1e4', 'p2m_x1e4', 'latency_mean_seconds', 'speedup_vs_teacher10')}
        for model in MODELS}
    counts = dict(scenes=len(comparisons), jobs=len(rows), quality_rows=len(per_cloud),
                  timing_observations=len(timings))
    # Stage within the result directory so replacements cannot truncate linked originals.
    with TemporaryDirectory(dir=str(root)) as tmp:
        stage = Path(tmp)
        write_csv(stage / 'summary.csv', rows)
        write_csv(stage / 'comparison.csv', list(comparisons.values()))
        write_csv(stage / 'per_cloud.csv', per_cloud)
        write_csv(stage / 'timing_runs.csv', timings)
        (stage / 'README.md').write_text(_readme(model_means), encoding='utf-8')
        write_json(stage / 'summary.json', dict(complete=True, benchmark_mode=plan['benchmark_mode'],
                                                settings=plan['settings'], environment=environment,
                                                counts=counts, model_means=model_means, results=rows))
        for name in ('summary.csv', 'comparison.csv', 'per_cloud.csv', 'timing_runs.csv',
                     'README.md', 'summary.json'):
            (stage / name).replace(root / name)
    return rows
