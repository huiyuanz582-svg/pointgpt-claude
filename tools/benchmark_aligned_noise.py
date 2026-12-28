"""Create and audit aligned PUNet test clouds, then measure four frozen models."""

import argparse
from datetime import datetime
from functools import partial
import hashlib
import os
from pathlib import Path, PureWindowsPath
import shutil
import sys
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / 'tools'):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

# Avoid tools/__init__.py and its CUDA imports during preparation and reporting.
import benchmark_generalization_comparison as comparison
import benchmark_teacher4_generalization as suite
from utils import aligned_noise_report as report
from utils.noise_calibration import ABD_SCENES, CLOUDS, PROTOCOL, discover_scenes
from utils.teacher4_generalization import dataset_root, scene_job

benchmark = suite.benchmark
PROTOCOL_PATH = 'docs/aligned_noise.md'
EXTRA_SOURCES = comparison.EXTRA_SOURCES + (
    'tools/benchmark_aligned_noise.py', 'utils/aligned_noise_data.py', 'utils/aligned_noise_report.py',
    'utils/noise_calibration.py', 'utils/student4_full_benchmark.py', 'datasets/scoredenoise/transforms.py',
    PROTOCOL_PATH)
STAGE2 = ROOT / 'experiments/input_ablation/stage2'
TEACHER = ROOT / 'experiments/L_consistency_plus/ckpt-best.pth'
VANILLA = STAGE2 / 'basic_10to4_seed0_20261118_084517_40/train/ckpt-best.pth'
METHOD = STAGE2 / 'mixed_10to4_local_endpoint_finetune_1epoch_seed0_20261118_035447_40/train/ckpt-best.pth'
CHECKPOINTS = dict(teacher_10=comparison.TEACHER_SHA256, teacher_4=comparison.TEACHER_SHA256,
                   student_baseline=comparison.VANILLA_SHA256, student_local_endpoint=comparison.METHOD_SHA256)
REPORTS = ('protocol.json', 'strength_per_cloud.csv', 'strength_summary.csv')


def sibling(root, suffix):
    return root.with_name(root.name + suffix)


def require_free_archive(root):
    for suffix in ('.zip', '.zip.tmp'):
        path = sibling(root, suffix)
        if path.exists() or path.is_symlink():
            raise FileExistsError(f'Archive already exists: {path}. Choose a new --output_root.')


def check_result_tree(root):
    """Only continue a dedicated suite directory. Never follow links on writes or packaging."""
    if root.is_symlink() or not (root / 'plan.json').is_file():
        raise ValueError(f'Expected an existing aligned result directory with plan.json: {root}')
    for path in root.rglob('*'):
        if path.is_symlink() or (path.is_file() and path.stat().st_nlink > 1):
            raise ValueError(f'Result files must not alias other files: {path}')
        if path.suffix.lower() in ('.xyz', '.off', '.pth', '.zip'):
            raise ValueError(f'Unexpected input or archive inside the result directory: {path}')
    if benchmark.load_json(root / 'plan.json').get('benchmark_mode') != 'aligned_noise':
        raise ValueError(f'Not an aligned noise run: {root}')


def output_paths(args, punet):
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output = args.output_root or ROOT / 'experiments' / f'aligned_noise_{stamp}_{os.getpid()}'
    output = output.expanduser()
    if output.is_symlink():
        raise ValueError(f'Refusing output symlink: {output}')
    output = output.resolve()
    dataset = sibling(output, '_dataset')
    protected = [punet, punet / 'pointclouds/test', punet / 'meshes/test',
                 punet / 'pointclouds/test/10000_poisson', punet / 'pointclouds/test/50000_poisson',
                 ROOT / 'data', ROOT / 'data/other-noise', args.data_root, args.data_root / 'other-noise']
    for path in (output, dataset):
        if path.is_symlink():
            raise ValueError(f'Refusing output symlink: {path}')
        for original in protected:
            source = original.expanduser().resolve()
            if source == path or source in path.parents or path in source.parents:
                raise ValueError(f'Keep outputs separate from input data: {path}, {source}')
    if not (args.resume and args.prepare_only):
        require_free_archive(output)
    if not args.resume:
        if output.exists() or dataset.exists():
            raise FileExistsError(f'Choose a fresh --output_root. To reuse audited data use --resume: {output}')
    else:
        if not dataset.is_dir():
            raise FileNotFoundError(f'Cannot resume without the original dataset: {dataset}')
        if output.exists():
            check_result_tree(output)
    return output, dataset


def verify_audit(directory, scenes, expected_hash=None):
    """Bind the disk audit, the discovered input bytes and every scheduled job."""
    manifest_path = directory / 'manifest.json'
    digest = benchmark.sha256_file(manifest_path)
    if expected_hash is not None and digest != expected_hash:
        raise ValueError('The data audit changed after planning')
    audit = benchmark.load_json(manifest_path)
    if (audit.get('passed') is not True or audit.get('seed') != 0 or audit.get('schema_version') != 1
            or audit.get('scene_count') != len(ABD_SCENES) or audit.get('pair_count') != len(ABD_SCENES) * CLOUDS):
        raise ValueError(f'Incomplete or failed data audit: {manifest_path}')
    if audit['reports_sha256'] != {name: benchmark.sha256_file(directory / name) for name in REPORTS}:
        raise ValueError('The protocol or measured strength tables changed')
    inputs = audit['input_files_sha256']
    seen = set()
    for scene in scenes:
        for path, value in scene['input_files_sha256'].items():
            if inputs.get(path) != value:
                raise ValueError(f'Unexpected or changed data since the noise audit: {path}')
            seen.add(path)
    if seen != set(inputs):
        raise ValueError('The plan and audit cover different files')
    return digest


def prepare(args, punet, directory):
    from utils.aligned_noise_data import prepare_dataset

    print(f'DATASET_ROOT={directory}\nAuditing all 24 scenes before loading any checkpoint.', flush=True)
    prepare_dataset(punet, directory, reuse=args.resume)
    scenes, ignored = discover_scenes(args.data_root, punet_root=punet, other_noise_root=directory / 'noisy',
                                      grid=ABD_SCENES)
    if ignored:
        raise ValueError(f'Unexpected directories in the new dataset: {ignored}')
    digest = verify_audit(directory, scenes)
    print(f'AUDIT=PASS  480 clouds  {directory / "strength_summary.csv"}', flush=True)
    return scenes, digest


def make_plan(args, scenes, audit_digest):
    config_path = ROOT / suite.DEFAULT_CONFIG
    config, dataset_path = suite.load_config(config_path, patch_batch=1)
    teacher = args.teacher_ckpt.expanduser().resolve()
    if benchmark.sha256_file(teacher) != comparison.TEACHER_SHA256:
        raise ValueError(f'Expected the frozen Teacher10 checkpoint: {teacher}')
    variants = [dict(id=f'teacher_{n}', kind='teacher', steps=n, checkpoint=str(teacher),
                     checkpoint_sha256=comparison.TEACHER_SHA256) for n in (10, 4)]
    variants.extend([
        comparison.student_variant(args.vanilla_ckpt, 'student_baseline', comparison.VANILLA_SHA256,
                                   6, config['model']),
        comparison.student_variant(args.method_ckpt, 'student_local_endpoint', comparison.METHOD_SHA256,
                                   1, config['model'])])
    settings = dict(
        seed=0, device=args.device, cpu_threads=int(config.get('cpu_threads', 8)),
        patch_batch=1, warmup=2, repeats=3, quality_repeat=0, vote_times=1, precision='float32, no autocast',
        teacher_step_size=0.3, teacher_decay=0.95, student_steps=4, student_eta=1.0,
        student_teacher_nodes=list(benchmark.NODES), student_decay=list(benchmark.SCHEDULE['student_decay']),
        sigma0='nominal', audit_manifest_sha256=audit_digest,
        timing_scope='GPU-resident whole cloud, FPS/KNN, patches, rollout and fusion',
        timing_excludes='loading, normalization, external H2D/D2H, metrics, file I/O and RNG setup',
        timing_clock='perf_counter_ns, synchronized CUDA at both ends',
        latency_std_scope='population SD over all 20 clouds x 3 repeats',
        throughput_scope='clouds or input points per second of serial inference',
        memory_scope='peak PyTorch allocated/reserved bytes including resident model and input, before metrics',
        extra_source_files=list(EXTRA_SOURCES), source_sha256=benchmark.source_hashes(EXTRA_SOURCES), **PROTOCOL)
    if settings['cpu_threads'] < 1:
        raise ValueError('cpu_threads must be positive')
    jobs = []
    for i, scene in enumerate(scenes):
        # Balance model positions across scenes while keeping the four measurements adjacent.
        offset = (i + i // len(variants)) % len(variants)
        for variant in variants[offset:] + variants[:offset]:
            jobs.append(scene_job(dict(scene, measure_efficiency=True), variant, config))
    plan = dict(schema_version=1, benchmark_mode='aligned_noise', settings=settings, variants=variants,
                config_files_sha256={str(p): benchmark.sha256_file(p) for p in (config_path, dataset_path) if p},
                jobs=jobs)
    validate_plan(plan)
    return plan


def validate_plan(plan):
    report.validate_plan(plan)
    if {v['id']: v['checkpoint_sha256'] for v in plan['variants']} != CHECKPOINTS:
        raise ValueError('The plan does not use the three frozen checkpoints')
    if plan['settings']['sigma0'] != 'nominal':
        raise ValueError('All four models require the nominal starting sigma')


def run_worker(plan_path, index):
    plan = benchmark.load_json(plan_path)
    validate_plan(plan)
    if index is None or not 0 <= index < len(plan['jobs']):
        raise ValueError('Invalid worker index')
    directory = sibling(plan_path.parent, '_dataset')
    verify_audit(directory, plan['jobs'], plan['settings']['audit_manifest_sha256'])
    job = plan['jobs'][index]
    paths = (Path(job['noisy_dir']), Path(job['clean_root']) / f'{job["points"]}_poisson',
             Path(job['mesh_root']) / 'test')
    files = {str((folder / (name + suffix)).resolve(strict=True)) for name in job['expected_names']
             for folder, suffix in zip(paths, ('.xyz', '.xyz', '.off'))}
    if files != set(job['input_files_sha256']):
        raise ValueError('Loader paths no longer refer to the audited inputs')
    # The shared worker checks actual input files and the checkpoint before and after inference.
    suite.run_worker(plan_path, index)


def check_snapshots(root, plan, *, restore_missing=False):
    """Resume can finish an interrupted initial copy. Offline reports read only archived files."""
    def check(saved, original, expected, source=False):
        if restore_missing and not saved.exists():
            saved.parent.mkdir(parents=True, exist_ok=True)
            with saved.open('xb') as handle:
                handle.write(original.read_bytes())
        data = saved.read_bytes()
        if source:
            data = data.replace(b'\r\n', b'\n')
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f'Archived source or configuration changed: {saved}')

    sources = plan['settings']['source_sha256']
    if set(sources) != set(benchmark.SOURCES + EXTRA_SOURCES):
        raise ValueError('Unexpected source snapshot list')
    for name, expected in sources.items():
        check(root / 'source' / name, ROOT / name, expected, source=True)
    check(root / 'measurement_protocol.md', ROOT / PROTOCOL_PATH, sources[PROTOCOL_PATH], source=True)
    for i, (path, expected) in enumerate(plan['config_files_sha256'].items()):
        saved = root / 'configs' / f'{i}_{PureWindowsPath(path).name}'
        check(saved, Path(path), expected)


def finish(root, plan, *, dataset=None):
    check_result_tree(root)
    validate_plan(plan)
    if benchmark.load_json(root / 'plan.json') != plan:
        raise ValueError('The saved execution plan changed during the run')
    check_snapshots(root, plan)
    audit_dir = root / 'audit'
    digest = plan['settings']['audit_manifest_sha256']
    if dataset is not None:
        verify_audit(dataset, plan['jobs'], digest)
        audit_dir.mkdir(exist_ok=True)
        for name in ('manifest.json',) + REPORTS:
            shutil.copyfile(dataset / name, audit_dir / name)
    verify_audit(audit_dir, plan['jobs'], digest)
    report.build_report(root, plan)
    if dataset is not None:
        require_free_archive(root)


def rebuild_archive(root):
    """Leave the original ZIP intact even if the report was unpacked next to it."""
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    archive = sibling(root, f'_report_{stamp}_{os.getpid()}.zip')
    with ZipFile(archive, 'x', ZIP_DEFLATED) as zipped:
        for path in sorted(root.rglob('*')):
            if path.is_file() and path.suffix != '.tmp':
                zipped.write(path, path.relative_to(root).as_posix())
    print(f'RESULT_ROOT={root}\nZIP={archive}', flush=True)


def print_plan(plan):
    print(f'{len(plan["jobs"])} jobs | Teacher10 / Teacher4 / Baseline4 / Local+Endpoint4 | '
          'sigma0=s | CD/P2M x1e4 | 2 warmups + 3 timed repeats | SOR and projection off', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_root', type=Path, default=ROOT / 'data')
    parser.add_argument('--punet_root', type=Path, help='PUNet directory with pointclouds/test and meshes/test')
    parser.add_argument('--teacher_ckpt', type=Path, default=TEACHER)
    parser.add_argument('--vanilla_ckpt', type=Path, default=VANILLA)
    parser.add_argument('--method_ckpt', type=Path, default=METHOD)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--output_root', type=Path, help='Result directory. XYZs go to its sibling <name>_dataset')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare_only', action='store_true', help='Generate and verify all files without a model')
    mode.add_argument('--report_only', type=Path, help='Rebuild a complete unpacked result without data or GPU')
    mode.add_argument('--worker_plan', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--resume', action='store_true', help='Re-audit prior data and continue the same run')
    parser.add_argument('--job_index', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.worker_plan:
        run_worker(args.worker_plan.resolve(), args.job_index)
        return
    if args.job_index is not None or args.device < 0 or (args.resume and not args.output_root):
        parser.error('Use a nonnegative --device. --resume requires --output_root.')
    if args.report_only:
        if args.resume or args.output_root:
            parser.error('Use --report_only with just the completed result directory')
        root = args.report_only.expanduser().absolute()
        finish(root, benchmark.load_json(root / 'plan.json'))
        rebuild_archive(root)
        return
    punet = dataset_root(args.data_root.expanduser().resolve(), 'PUNet', args.punet_root)
    output, dataset = output_paths(args, punet)
    print(f'OUTPUT_ROOT={output}', flush=True)
    scenes, digest = prepare(args, punet, dataset)
    if args.prepare_only:
        return
    plan = make_plan(args, scenes, digest)
    # A successful --prepare_only run has a dataset but no result plan yet.
    args.output_root, args.resume, args.plan_only = output, args.resume and output.exists(), False
    if args.resume:
        if benchmark.load_json(output / 'plan.json') != plan:
            raise ValueError('Resume requires identical inputs, checkpoints, code and settings')
        check_snapshots(output, plan, restore_missing=True)
    suite.execute_plan(args, plan, __file__, 'aligned_noise', PROTOCOL_PATH, plan_printer=print_plan,
                       result_validator=report.validate_result, report_builder=partial(finish, dataset=dataset))


if __name__ == '__main__':
    main()
