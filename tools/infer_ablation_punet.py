"""串行重评消融：无 SOR/后处理，不保存 XYZ。

默认 PUNet 高斯八场景，评测 scratch、FC head、decoder reinit、single-step training、no P2M、
T=1 inference、equal fusion、full 共8行；不包含原始坐标回归 PointGPT。
除 T=1 行遵循原消融配置的单步 eta=1 外，其余推理统一 T=10。
--suite generalization 只评测 FC head 和 decoder reinit，T=10：
PUNet 四种其他噪声32条件 + PCNet高斯6条件，每个模型700云。
追加 --exclude-punet-noise laplace 可跳过 Laplace，变为每模型30条件、540云。
--suite pcnet-gaussian-10k 默认只评测 scratch、T=1、single-step training、no P2M、equal fusion：
PCNet 高斯 10K 的 1%/2% 两条件，每变体20云，合计100云，使用已有训练权重。
--dry-run 仅核验文件、配置和数据配对，不加载模型或写输出。
"""

import argparse
import copy
import csv
import gc
import json
import math
import os
from pathlib import Path
import statistics
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / 'tools'))
from denoise_metrics import CONDITION_FIELDS, METRICS, compute_metrics, load_points


# id: (checkpoint folder, fallback yaml, paper label)
VARIANTS = {
    'scratch': ('abl_scratch', 'finetune_scoredenoise.yaml', 'w/o pre-training'),
    'fc_head': ('abl_fc_decoder', 'ablation/abl_fc_decoder.yaml', 'fresh FC head'),
    'decoder_reinit': ('abl_decoder_reinit', 'ablation/abl_decoder_reinit.yaml', 'w/o decoder init'),
    'single_step_train': ('abl_single_step', 'ablation/abl_single_step_train.yaml', 'w/o unrolled training'),
    'no_p2m': ('abl_no_p2m', 'ablation/abl_no_p2m.yaml', 'w/o surface term'),
    't1': (None, 'ablation/abl_T1.yaml', 'single-step inference (T=1)'),
    'equal_fusion': (None, 'ablation/abl_equal_fusion.yaml', 'w/o soft fusion'),
    'full': (None, 'finetune_scoredenoise.yaml', 'Ours (full)'),
}
ABLATION_FLAGS = ('causal_attn', 'decoder_random_init', 'fc_decoder',
                  'fusion_uniform', 'no_loss_weight')
INFERENCE_FIELDS = ['steps', 'step_size', 'decay', 'fuse_tau_ratio', 'sor']
GENERALIZATION_VARIANTS = ('fc_head', 'decoder_reinit')
PCNET_ABLATION_VARIANTS = ('scratch', 't1', 'single_step_train', 'no_p2m', 'equal_fusion')
OTHER_NOISE_FOLDERS = {
    'anisotropic_gaussian': ('cov', '_cov'),
    'laplace': ('lap', '_lap'),
    'discrete': ('discrete', ''),
    'uniform_ball': ('uniform_ball', ''),
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=('punet-gaussian', 'generalization', 'pcnet-gaussian-10k'),
                        default='punet-gaussian',
                        help='generalization: PUNet其他噪声 + PCNet高斯；'
                             'pcnet-gaussian-10k: 仅PCNet高斯10K的1%/2%两个条件')
    parser.add_argument('--exclude-punet-noise', nargs='+', choices=OTHER_NOISE_FOLDERS,
                        default=[], help='仅generalization：跳过指定PUNet噪声，例如laplace；不影响PCNet')
    parser.add_argument('--ablation-root', type=Path, default=REPO_ROOT / 'experiments/ablation')
    parser.add_argument('--full-checkpoint', type=Path,
                        default=REPO_ROOT / 'experiments/L_consistency_plus/ckpt-best.pth')
    parser.add_argument('--data-root', type=Path, default=REPO_ROOT / 'data')
    parser.add_argument('--output-dir', type=Path, required=True,
                        help='必须是尚不存在的新目录；不会覆盖或续跑旧结果')
    parser.add_argument('--variants', nargs='+', choices=VARIANTS,
                        help='PUNet高斯默认全部8行；generalization仅fc_head/decoder_reinit；'
                             'pcnet-gaussian-10k默认scratch/t1/single_step_train/no_p2m/equal_fusion')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--patch-batch', type=int, default=None)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    if args.exclude_punet_noise and args.suite != 'generalization':
        parser.error('--exclude-punet-noise requires --suite generalization')
    if args.variants is None:
        default_variants = {
            'punet-gaussian': tuple(VARIANTS),
            'generalization': GENERALIZATION_VARIANTS,
            'pcnet-gaussian-10k': PCNET_ABLATION_VARIANTS,
        }
        args.variants = list(default_variants[args.suite])
    if args.suite == 'generalization' and not set(args.variants) <= set(GENERALIZATION_VARIANTS):
        parser.error('generalization supports only fc_head and decoder_reinit (T=10)')
    if args.patch_batch is not None and args.patch_batch < 1:
        parser.error('--patch-batch must be positive')
    if len(set(args.variants)) != len(args.variants):
        parser.error('--variants must not contain duplicates')
    return args


def discover_cases(data_root, suite='punet-gaussian', exclude_punet_noise=()):
    excluded = set(exclude_punet_noise)
    if excluded - set(OTHER_NOISE_FOLDERS):
        raise ValueError(f'Unknown PUNet noise families: {sorted(excluded - set(OTHER_NOISE_FOLDERS))}')
    if excluded and suite != 'generalization':
        raise ValueError('PUNet noise exclusions require generalization suite')
    if suite == 'punet-gaussian':
        conditions = [('PUNet', 'gaussian', n, noise)
                      for n in (10000, 50000) for noise in (0.01, 0.02, 0.025, 0.03)]
    elif suite == 'pcnet-gaussian-10k':
        conditions = [('PCNet', 'gaussian', 10000, noise) for noise in (0.01, 0.02)]
    elif suite == 'generalization':
        conditions = [('PUNet', family, n, noise) for family in OTHER_NOISE_FOLDERS if family not in excluded
                      for n in (10000, 50000) for noise in (0.01, 0.02, 0.025, 0.03)]
        conditions += [('PCNet', 'gaussian', n, noise)
                       for n in (10000, 50000) for noise in (0.01, 0.02, 0.03)]
    else:
        raise ValueError(f'Unknown suite: {suite}')
    cases = []
    for dataset, family, resolution, noise in conditions:
        if dataset == 'PCNet':
            reference = data_root / 'PCNet'
            noisy_dir = reference / 'noisy' / f'PCNet_{resolution}_poisson_{noise}'
            expected_clouds = 10
        else:
            reference = data_root / 'ScoreDenoise/PUNet'
            expected_clouds = 20
            tag = f'PUNet_{resolution}_poisson_{noise}'
            if family == 'gaussian':
                noisy_dir = data_root / 'ScoreDenoise/examples/pointclouds/test' / tag
            else:
                folder, suffix = OTHER_NOISE_FOLDERS[family]
                noisy_dir = data_root / 'other-noise' / folder / f'{tag}{suffix}'
                # Match the full model's 40-scene evaluator: use the user's
                # other-noise data, including its legacy flat cov/lap layout.
                if suffix and not noisy_dir.is_dir():
                    noisy_dir = data_root / 'other-noise' / f'{tag}{suffix}'
        clean_dir = reference / 'pointclouds/test' / f'{resolution}_poisson'
        mesh_dir = reference / 'meshes/test'
        names = {p.stem for p in clean_dir.glob('*.xyz')}
        if len(names) != expected_clouds:
            raise ValueError(f'{clean_dir}: expected {expected_clouds} clean clouds, got {len(names)}')
        missing_meshes = [s for s in sorted(names) if not (mesh_dir / f'{s}.off').is_file()]
        if missing_meshes:
            raise FileNotFoundError(f'{mesh_dir}: missing meshes {missing_meshes}')
        noisy_names = {p.stem for p in noisy_dir.glob('*.xyz')}
        if noisy_names != names:
            raise ValueError(f'{noisy_dir}: missing={sorted(names - noisy_names)}, '
                             f'extra={sorted(noisy_names - names)}')
        cases.append(dict(dataset=dataset, noise_family=family,
                          resolution=resolution, noise=noise, names=sorted(names),
                          clean_dir=clean_dir, noisy_dir=noisy_dir, mesh_dir=mesh_dir))
    return cases


def prepare_jobs(args):
    import yaml

    jobs = []
    for variant in args.variants:
        folder, fallback, label = VARIANTS[variant]
        checkpoint = ((args.ablation_root / folder / 'ckpt-best.pth') if folder
                      else args.full_checkpoint).resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        archive = checkpoint.with_name('config.yaml')
        config_path = archive if archive.is_file() else REPO_ROOT / 'cfgs/PointGPT-L' / fallback
        with config_path.open(encoding='utf-8') as stream:
            config = yaml.safe_load(stream)
        if not isinstance(config, dict) or not isinstance(config.get('model'), dict):
            raise ValueError(f'{config_path}: missing model configuration')
        config = copy.deepcopy(config)
        # Archive describes training. T1 and equal fusion are inference-only
        # overrides on the full checkpoint; never reinitialize learned weights.
        expected_flag = {'fc_head': 'fc_decoder', 'decoder_reinit': 'decoder_random_init'}.get(variant)
        ablation = config.get('ablation', {})
        for flag in ABLATION_FLAGS:
            actual = ablation.get(flag, config['model'].get('abl_' + flag, False))
            if bool(actual) != (flag == expected_flag):
                raise ValueError(f'{variant}: {config_path} has unexpected ablation.{flag}={actual}')
        if variant == 'single_step_train' and config.get('consistency', {}).get('enable', False):
            raise ValueError(f'{variant}: expected consistency.enable=False')
        if variant == 'no_p2m' and float(config.get('p2m_weight', -1)) != 0:
            raise ValueError(f'{variant}: expected p2m_weight=0')
        inference = dict(
            patch_size=int(config['npoints']), seed_ratio=3,
            patch_batch=args.patch_batch or int(config.get('test_patch_batch', 2)),
            num_steps=1 if variant == 't1' else 10,
            step_size=1.0 if variant == 't1' else float(config['langevin']['step_size']),
            decay=float(config['langevin']['decay']),
            fuse_tau_ratio=0.0 if variant == 'equal_fusion' else float(config.get('fuse_tau_ratio', 0.5)),
        )
        if inference['patch_size'] < 1 or inference['patch_batch'] < 1:
            raise ValueError(f'{variant}: patch size/batch must be positive')
        for key in ('step_size', 'decay', 'fuse_tau_ratio'):
            if not math.isfinite(inference[key]) or inference[key] < 0:
                raise ValueError(f'{variant}: invalid {key}')
        if inference['step_size'] == 0 or not 0 < inference['decay'] <= 1:
            raise ValueError(f'{variant}: invalid step_size/decay')
        # Check the controlled comparison, including scratch's shared architecture.
        if variant != 't1' and inference['step_size'] != 0.3:
            raise ValueError(f'{variant}: expected eta=0.3, inspect {config_path}')
        if inference['decay'] != 0.95 or (variant != 'equal_fusion' and inference['fuse_tau_ratio'] != 0.5):
            raise ValueError(f'{variant}: expected gamma=0.95 and soft-fusion tau=0.5')
        config['sor_enable'] = False
        config['surface_projection'] = {'enable': False}
        config['langevin'] = {k: inference[k] for k in ('num_steps', 'step_size', 'decay')}
        config['fuse_tau_ratio'] = inference['fuse_tau_ratio']
        jobs.append(dict(variant=variant, label=label, checkpoint=str(checkpoint),
                         checkpoint_bytes=checkpoint.stat().st_size,
                         config_source=str(config_path.resolve()),
                         config_source_kind='checkpoint_archive' if config_path == archive else 'repository_fallback',
                         effective_config=config, inference=inference))
    return jobs


def inference_columns(job):
    inf = job['inference']
    return dict(steps=inf['num_steps'], step_size=inf['step_size'], decay=inf['decay'],
                fuse_tau_ratio=inf['fuse_tau_ratio'], sor='off')


def infer_case(case, model, cd_metric, device, job):
    import torch
    from tools.runner_finetune import patch_based_denoise
    from utils.p2m_loss import normalize_sphere

    for name in case['names']:
        clean = load_points(case['clean_dir'] / f'{name}.xyz', device)
        noisy = load_points(case['noisy_dir'] / f'{name}.xyz', device)
        if len(clean) != case['resolution'] or noisy.shape != clean.shape:
            raise ValueError(f'Unexpected point count: {case["noisy_dir"] / name}')
        _, center, scale = normalize_sphere(clean.unsqueeze(0))
        if not torch.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError(f'Degenerate clean cloud: {name}')
        try:
            pred_norm = patch_based_denoise(model, (noisy - center[0]) / scale[0],
                                           case['noise'], **job['inference'])
        except SystemExit as error:
            raise RuntimeError(f'Patch inference stopped before completing {name}') from error
        pred = pred_norm * scale[0] + center[0]
        if pred.shape != noisy.shape:
            raise RuntimeError(f'Output point count changed without SOR: {name}')
        row = {key: case[key] for key in CONDITION_FIELDS}
        row.update(variant=job['variant'], cloud=name, noisy_points=len(noisy),
                   pred_points=len(pred), clean_points=len(clean), **inference_columns(job))
        row.update(compute_metrics(pred, clean, case['mesh_dir'] / f'{name}.off', cd_metric, device))
        yield row


def save_info(path, info):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


def main(argv=None):
    args = parse_args(argv)
    jobs = prepare_jobs(args)
    data_root = args.data_root.resolve()
    cases = discover_cases(data_root, args.suite, args.exclude_punet_noise)
    output_dir = args.output_dir.resolve()
    for job in jobs:
        print(f'{job["variant"]}: {job["checkpoint"]}; {inference_columns(job)}; '
              f'config={job["config_source"]} ({job["config_source_kind"]})', flush=True)
        if job['config_source_kind'] == 'repository_fallback':
            print('  NOTE: archived training config is absent; using the named repository '
                  'ablation config. Training provenance is not inferred from the filename.', flush=True)
    expected_clouds = len(jobs) * sum(len(case['names']) for case in cases)
    if args.exclude_punet_noise:
        print(f'Excluded PUNet noise families: {", ".join(args.exclude_punet_noise)}', flush=True)
    print(f'Plan ({args.suite}): {len(jobs)} variants x {len(cases)} conditions = '
          f'{len(jobs) * len(cases)} conditions, {expected_clouds} clouds; '
          'SOR off; no postprocessing; no XYZ; CD/P2M(0)/P2M(0.005) x1e4', flush=True)
    if output_dir.exists():
        raise FileExistsError(f'Choose a new --output-dir: {output_dir}')
    if args.dry_run:
        print('Dry run passed (file/config/pairing checks only; checkpoint tensors not loaded).')
        return

    import torch
    from easydict import EasyDict
    from extensions.chamfer_dist import ChamferDistanceL2
    from tools import builder
    from utils import misc

    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('PointGPT inference requires a visible CUDA device')
    torch.cuda.set_device(device)
    os.chdir(REPO_ROOT)
    torch.backends.cudnn.benchmark = True
    info = dict(status='running', suite=args.suite, variants=jobs, data_root=str(data_root),
                excluded_punet_noise_families=sorted(set(args.exclude_punet_noise)),
                seed=args.seed, device=str(device), gpu=torch.cuda.get_device_name(device),
                torch=torch.__version__, cuda=torch.version.cuda, sor='off', postprocessing='none',
                p2m_min_triangle_areas=[0.0, 0.005], metrics_scale=1e4, save_xyz=False,
                cd_definition='bidirectional mean squared sum; clean-cloud unit sphere; x1e4',
                p2m_definition='bidirectional mean squared point/face sum; mesh unit sphere; x1e4',
                expected_conditions=len(jobs) * len(cases), expected_clouds=expected_clouds,
                completed_conditions=0, completed_clouds=0, completed_variants=[],
                noisy_dirs=[str(c['noisy_dir']) for c in cases])
    output_dir.mkdir(parents=True, exist_ok=False)
    info_path = output_dir / 'run_info.json'
    save_info(info_path, info)
    cloud_fields = ['variant'] + CONDITION_FIELDS + INFERENCE_FIELDS + [
        'cloud', 'noisy_points', 'pred_points', 'clean_points'] + METRICS
    summary_fields = ['variant'] + CONDITION_FIELDS + INFERENCE_FIELDS + ['n_clouds'] + METRICS
    overall_fields = ['variant', 'label'] + INFERENCE_FIELDS + ['n_conditions', 'n_clouds'] + METRICS
    model = None
    try:
        with (output_dir / 'per_cloud.csv').open('x', newline='', encoding='utf-8') as cf, \
             (output_dir / 'summary.csv').open('x', newline='', encoding='utf-8') as sf, \
             (output_dir / 'overall.csv').open('x', newline='', encoding='utf-8') as of:
            cw, sw, ow = (csv.DictWriter(f, fieldnames=fields) for f, fields in
                          [(cf, cloud_fields), (sf, summary_fields), (of, overall_fields)])
            for writer in (cw, sw, ow):
                writer.writeheader()
            cd_metric = ChamferDistanceL2().to(device)
            for job in jobs:
                info['active_variant'] = job['variant']
                save_info(info_path, info)
                config = EasyDict(copy.deepcopy(job['effective_config']))
                threads = int(config.get('cpu_threads', 8))
                if threads > 0:
                    torch.set_num_threads(threads)
                gpu_fraction = float(config.get('gpu_mem_fraction', 0))
                if gpu_fraction > 0:
                    torch.cuda.set_per_process_memory_fraction(gpu_fraction, device)
                misc.set_random_seed(args.seed)
                builder.inject_ablation(config)
                model = builder.model_builder(config.model)
                # Strict test loading. Never call training-time reinitialization.
                builder.load_model(model, job['checkpoint'])
                model = model.to(device).eval()
                misc.set_random_seed(args.seed)
                summaries = []
                with torch.no_grad():
                    for case in cases:
                        rows = []
                        for row in infer_case(case, model, cd_metric, device, job):
                            cw.writerow(row)
                            cf.flush()
                            rows.append(row)
                            info['completed_clouds'] += 1
                            print(f'{job["variant"]} {case["dataset"]}/{case["noise_family"]} '
                                  f'{case["resolution"]}/{case["noise"]} '
                                  f'{row["cloud"]}: ' + ' '.join(f'{k}={row[k]:.6f}' for k in METRICS), flush=True)
                        if len(rows) != len(case['names']):
                            raise RuntimeError(f'Incomplete condition: {case["noisy_dir"]}')
                        summary = {key: case[key] for key in CONDITION_FIELDS}
                        summary.update(variant=job['variant'], n_clouds=len(rows), **inference_columns(job))
                        summary.update((key, statistics.mean(row[key] for row in rows)) for key in METRICS)
                        sw.writerow(summary)
                        sf.flush()
                        summaries.append(summary)
                        info['completed_conditions'] += 1
                        save_info(info_path, info)
                overall = dict(variant=job['variant'], label=job['label'],
                               n_conditions=len(summaries), n_clouds=sum(s['n_clouds'] for s in summaries),
                               **inference_columns(job))
                overall.update((key, statistics.mean(s[key] for s in summaries)) for key in METRICS)
                ow.writerow(overall)
                of.flush()
                info['completed_variants'].append(job['variant'])
                save_info(info_path, info)
                del model
                model = None
                gc.collect()
                torch.cuda.empty_cache()
        if info['completed_clouds'] != expected_clouds or info['completed_conditions'] != len(jobs) * len(cases):
            raise RuntimeError('Incomplete ablation suite')
        info['status'] = 'complete'
        info.pop('active_variant', None)
    except BaseException as error:
        info['status'] = 'failed'
        info['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        save_info(info_path, info)
    print(f'Completed. Results: {output_dir}', flush=True)


if __name__ == '__main__':
    main()
