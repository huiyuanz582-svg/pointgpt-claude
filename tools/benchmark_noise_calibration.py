"""PUNet quality only. Default A/B/C, or round 3 A/B/D with --reuse_zip ROUND2.zip."""

import argparse
from datetime import datetime
from functools import partial
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / 'tools'):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import benchmark_generalization_comparison as comparison
import benchmark_teacher4_generalization as generalization
from utils.noise_calibration import (
    ABD_GROUPS, ABD_MODE, ABD_SCENES, CLOUDS, FACTORS, GROUPS, MODE, PROTOCOL, SCENES, SCHEMA,
    build_report, discover_scenes, make_jobs, prepare_abd, validate_plan, validate_result)

benchmark = generalization.benchmark
PROTOCOL_PATH = 'docs/noise_calibration.md'
ABD_PROTOCOL_PATH = 'docs/noise_calibration_abd.md'
EXTRA_SOURCES = comparison.EXTRA_SOURCES + (
    'tools/benchmark_noise_calibration.py', 'utils/noise_calibration.py',
    'utils/student4_full_benchmark.py', 'datasets/scoredenoise/transforms.py', PROTOCOL_PATH)
STAGE2 = ROOT / 'experiments/input_ablation/stage2'
TEACHER = ROOT / 'experiments/L_consistency_plus/ckpt-best.pth'
VANILLA = STAGE2 / 'basic_10to4_seed0_20261118_084517_40/train/ckpt-best.pth'
METHOD = STAGE2 / 'mixed_10to4_local_endpoint_finetune_1epoch_seed0_20261118_035447_40/train/ckpt-best.pth'


def make_plan(args, round2_data=None):
    if getattr(benchmark, 'NOISE_CALIBRATION_SCHEMA', None) != SCHEMA:
        raise RuntimeError('Sync the matching tools/benchmark_teacher10_six.py before running calibration')
    config_path = ROOT / generalization.DEFAULT_CONFIG
    config, dataset_path = generalization.load_config(config_path, patch_batch=1)
    checkpoint = args.teacher_ckpt.expanduser().resolve()
    teacher_hash = benchmark.sha256_file(checkpoint)
    if teacher_hash != comparison.TEACHER_SHA256:
        raise ValueError(f'Teacher checkpoint differs from the frozen Teacher10: {checkpoint}')
    variants = [dict(id=f'teacher_{n}', kind='teacher', steps=n, checkpoint=str(checkpoint),
                     checkpoint_sha256=teacher_hash) for n in (10, 4)]
    variants.extend([
        comparison.student_variant(args.vanilla_ckpt, 'student_baseline', comparison.VANILLA_SHA256,
                                   6, config['model']),
        comparison.student_variant(args.method_ckpt, 'student_local_endpoint', comparison.METHOD_SHA256,
                                   1, config['model'])])
    abd = round2_data is not None
    extra_sources = EXTRA_SOURCES + ((ABD_PROTOCOL_PATH,) if abd else ())
    scenes, ignored = discover_scenes(args.data_root, other_noise_root=args.other_noise_root,
                                      punet_root=args.punet_root, grid=ABD_SCENES if abd else SCENES)
    settings = dict(
        seed=args.seed, device=args.device, cpu_threads=int(config.get('cpu_threads', 8)),
        patch_batch=1, warmup=0, repeats=0, vote_times=1, precision='float32, no autocast',
        teacher_step_size=0.3, teacher_decay=0.95, student_steps=4, student_eta=1.0,
        student_teacher_nodes=list(benchmark.NODES), student_decay=list(benchmark.SCHEDULE['student_decay']),
        factors=FACTORS, extra_source_files=list(extra_sources),
        source_sha256=benchmark.source_hashes(extra_sources), **PROTOCOL)
    plan = dict(schema_version=SCHEMA, benchmark_mode=MODE, settings=settings, variants=variants,
                config_files_sha256={str(p): benchmark.sha256_file(p) for p in (config_path, dataset_path) if p},
                jobs=make_jobs(scenes, variants, config, groups=ABD_GROUPS if abd else GROUPS),
                ignored_directories=ignored)
    if abd:
        prepare_abd(plan, round2_data)
    else:
        validate_plan(plan)
    return plan


def print_plan(plan):
    print('Teacher10 / Teacher4 / Vanilla4 / Local+Endpoint4 | CD and P2M x1e4 only | '
          'min_triangle_area=0.0 | SOR and projection off', flush=True)
    if plan['benchmark_mode'] == ABD_MODE:
        print('Round 3: A = s, B = s*k, D = clip(s, 0.005, 0.020). Round 2 ZIP verified.\n'
              '1%: reuse A/B, D=A | 2%: run A/B, D=A | 2.5%: run A/B/D | 3%: reuse A/B, run D.\n'
              '24 scenes x 4 models x 3 groups = 288 rows (144 new, 96 round 2, 48 D=A).\n'
              'New inference: 144 jobs, 2880 clouds. No timing.', flush=True)
        for job in plan['jobs']:
            if job['variant']['id'] == 'teacher_10':
                print(f'  {job["condition"]}  {job["noisy_dir"]}', flush=True)
        return
    print('A = s, B = s*k, C = s*k/clean_radius. Same input files in every group.', flush=True)
    for job in plan['jobs']:
        if job['variant']['id'] == 'teacher_10' and job['calibration'] == 'A':
            print(f'{job["dataset"]} {job["points"]} {job["noise"]:.0%} '
                  f'k={FACTORS[job["dataset"]]:.8f}  {job["noisy_dir"]}', flush=True)
    count = len(plan['jobs'])
    print(f'12 scenes x 4 models x 3 groups = {count} jobs, {count * CLOUDS} clouds.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_root', type=Path, default=ROOT / 'data')
    parser.add_argument('--punet_root', type=Path)
    parser.add_argument('--other_noise_root', type=Path)
    parser.add_argument('--teacher_ckpt', type=Path, default=TEACHER)
    parser.add_argument('--vanilla_ckpt', type=Path, default=VANILLA)
    parser.add_argument('--method_ckpt', type=Path, default=METHOD)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output_root', type=Path)
    parser.add_argument('--reuse_zip', type=Path, help='Start A/B/D using the original round 2 ZIP')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--resume', action='store_true', help='Validate completed jobs and run missing jobs')
    mode.add_argument('--plan_only', action='store_true', help='Check paths and hashes without loading models')
    mode.add_argument('--report_only', type=Path, help='Rebuild tables and ZIP from completed results')
    mode.add_argument('--worker_plan', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--job_index', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.worker_plan:
        plan = benchmark.load_json(args.worker_plan)
        validate_plan(plan)
        if args.job_index is None or not 0 <= args.job_index < len(plan['jobs']):
            parser.error('--worker_plan requires a valid --job_index')
        generalization.run_worker(args.worker_plan.resolve(), args.job_index)
        return
    if args.report_only:
        root = args.report_only.expanduser().resolve()
        build_report(root, benchmark.load_json(root / 'plan.json'))
        benchmark.package(root)
        return
    if args.job_index is not None or args.device < 0 or not 0 <= args.seed < 2 ** 32:
        parser.error('Use a nonnegative device, a uint32 seed and no manual job selection')
    if args.resume and args.output_root is None:
        parser.error('--resume requires the existing --output_root')
    if args.output_root is None:
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        prefix = ABD_MODE if args.reuse_zip else MODE
        args.output_root = ROOT / 'experiments' / f'{prefix}_{stamp}_{os.getpid()}'
    round2_data = args.reuse_zip.expanduser().read_bytes() if args.reuse_zip else None
    plan = make_plan(args, round2_data)
    generalization.execute_plan(
        args, plan, __file__, plan['benchmark_mode'], ABD_PROTOCOL_PATH if args.reuse_zip else PROTOCOL_PATH,
        plan_printer=print_plan, result_validator=validate_result,
        report_builder=partial(build_report, round2_data=round2_data))


if __name__ == '__main__':
    main()
