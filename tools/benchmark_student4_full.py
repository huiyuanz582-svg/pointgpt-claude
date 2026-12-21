"""Teacher4 / Vanilla4 / Method4: 38 quality scenes, SOR off, P2M triangle area 0.

Only cov/discrete/uniform_ball 10k/1% and 50k/3% measure efficiency.
Export Gaussian PUNet and PCNet 50k/3% predictions in world coordinates.
"""

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / 'tools'):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import benchmark_generalization_comparison as comparison
import benchmark_teacher4_generalization as generalization
from utils.student4_full_benchmark import (
    FAMILIES, MODE, build_report, discover_scenes, validate_plan, validate_result)
from utils.teacher4_generalization import scene_job

benchmark = generalization.benchmark
EXTRA_SOURCES = generalization.EXTRA_SOURCES + (
    'tools/benchmark_generalization_comparison.py', 'tools/benchmark_student4_full.py',
    'utils/student4_full_benchmark.py')


def make_plan(args):
    config_path = args.config.expanduser().resolve()
    config, dataset_path = generalization.load_config(config_path, args.patch_batch)
    checkpoint = args.teacher_ckpt.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Missing Teacher checkpoint: {checkpoint}. '
                                'In Docker use a mounted, project-relative path.')
    teacher_hash = benchmark.sha256_file(checkpoint)
    if teacher_hash != args.expected_checkpoint_sha256.lower():
        raise ValueError('Teacher checkpoint SHA256 differs from the original teacher identity')
    variants = [dict(id='teacher_4', kind='teacher', steps=4, checkpoint=str(checkpoint),
                     checkpoint_sha256=teacher_hash),
                comparison.student_variant(args.vanilla_ckpt, 'student_baseline',
                                           args.expected_vanilla_sha256, 6, config['model']),
                comparison.student_variant(args.method_ckpt, 'student_local_endpoint',
                                           args.expected_method_sha256, 1, config['model'])]
    if len({v['checkpoint_sha256'] for v in variants}) != 3:
        raise ValueError('Teacher4 / Vanilla4 / Method4 require three distinct checkpoints')
    scenes, ignored = discover_scenes(
        args.data_root, punet_noisy_root=args.punet_noisy_root, other_noise_root=args.other_noise_root,
        pcnet_noisy_root=args.pcnet_noisy_root, punet_root=args.punet_root, pcnet_root=args.pcnet_root)
    settings = dict(
        seed=args.seed, device=args.device, repeats=args.repeats, warmup=args.warmup,
        patch_batch=args.patch_batch, cpu_threads=int(config.get('cpu_threads', 8)),
        teacher_steps=4, teacher_step_size=0.3, teacher_decay=0.95,
        student_steps=4, student_teacher_nodes=list(benchmark.NODES),
        student_eta=1.0, student_decay=list(benchmark.SCHEDULE['student_decay']),
        sor_enabled=False, surface_projection_enabled=False,
        p2m_min_triangle_area=args.p2m_min_triangle_area,
        xyz_scope='PUNet Gaussian and PCNet Gaussian 50k/3%; all clouds; repeat0; world coordinates',
        efficiency_scope='cov/discrete/uniform_ball only; each 10k/1% and 50k/3%',
        timing_scope='GPU-resident normalized noisy cloud -> GPU denoised cloud; FPS/KNN/patches/rollout/fusion',
        timing_excludes='loading/normalization/external H2D-D2H/quality metrics/XYZ and file I/O/RNG setup',
        timing_clock='perf_counter_ns with CUDA synchronization before and after',
        throughput_scope='serial inference-only: total clouds or input points / summed measured intervals',
        quality_repeat=0, vote_times=1, precision='float32, no autocast',
        latency_std_scope='population SD over all clouds x repeats, not SD of the round means',
        memory_scope='PyTorch allocator peak through inference endpoint; includes one model/input; excludes metrics',
        memory_limit_note='The configured memory budget is not a measured peak',
        extra_source_files=list(EXTRA_SOURCES), source_sha256=benchmark.source_hashes(EXTRA_SOURCES))
    if settings['cpu_threads'] < 1:
        raise ValueError('cpu_threads must be positive')
    config_files = [config_path] + ([dataset_path] if dataset_path else [])
    plan = dict(schema_version=4, benchmark_mode=MODE, settings=settings, variants=variants,
                config_files_sha256={str(p): benchmark.sha256_file(p) for p in config_files},
                jobs=[scene_job(scene, variant, config) for scene in scenes for variant in variants],
                ignored_directories=ignored)
    validate_plan(plan)
    return plan


def print_plan(plan):
    print('Teacher4 (direct prefix) / Vanilla4 / Method4; SOR off; projection off; '
          'bidirectional P2M min_triangle_area=0.0', flush=True)
    first = plan['variants'][0]['id']
    for family in FAMILIES:
        jobs = [j for j in plan['jobs'] if j['dataset'] == family and j['variant']['id'] == first]
        print(f'{family}: {len(jobs)} quality scenes per model', flush=True)
        for job in jobs:
            print(f'  {job["points"]} / {job["noise"]:.4%}: {job["expected_clouds"]} clouds, '
                  f'efficiency={job["measure_efficiency"]}, save_xyz={job["save_xyz"]}\n'
                  f'    {job["noisy_dir"]}', flush=True)
    for item in plan['ignored_directories']:
        print(f'Excluded: {item["reason"]}: {item["path"]}', flush=True)
    print('38 scenes x 3 models = 114 quality rows; 6 efficiency scenes/model = 18 efficiency rows. '
          'XYZ: Gaussian PUNet/PCNet 50k/3%, all clouds, each model.', flush=True)


def main():
    parser = generalization.argument_parser()
    parser.description = __doc__
    parser.add_argument('--punet_noisy_root', type=Path, help='PUNet Gaussian noisy scene root')
    parser.add_argument('--vanilla_ckpt', type=Path)
    parser.add_argument('--method_ckpt', type=Path)
    parser.add_argument('--expected_vanilla_sha256', default=comparison.VANILLA_SHA256)
    parser.add_argument('--expected_method_sha256', default=comparison.METHOD_SHA256)
    parser.add_argument('--p2m_min_triangle_area', type=float, choices=(0.0,), default=0.0)
    parser.set_defaults(expected_checkpoint_sha256=comparison.TEACHER_SHA256)
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.worker_plan:
        if args.job_index is None:
            parser.error('--worker_plan requires --job_index')
        validate_plan(benchmark.load_json(args.worker_plan))
        generalization.run_worker(args.worker_plan.resolve(), args.job_index)
        return
    if args.report_only:
        root = args.report_only.expanduser().resolve()
        build_report(root, benchmark.load_json(root / 'plan.json'))
        benchmark.package(root)
        return
    if any(p is None for p in (args.teacher_ckpt, args.vanilla_ckpt, args.method_ckpt)):
        parser.error('Provide --teacher_ckpt, --vanilla_ckpt and --method_ckpt')
    if not 0 <= args.seed < 2 ** 32 or args.device < 0 or min(args.patch_batch, args.warmup, args.repeats) < 1:
        parser.error('Require uint32 seed, nonnegative device and positive patch_batch/warmup/repeats')
    if args.resume and args.output_root is None:
        parser.error('--resume requires the existing --output_root')
    generalization.execute_plan(
        args, make_plan(args), __file__, 'student4_full_p2m0', 'docs/student4_full_evaluation.md',
        plan_printer=print_plan, result_validator=validate_result, report_builder=build_report)


if __name__ == '__main__':
    main()
