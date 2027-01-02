"""Evaluate the six frozen PointGPT variants or one pair of PUNet controls."""

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path, PureWindowsPath
import sys
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / 'tools'):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

# Standalone imports keep planning and offline reporting independent of CUDA.
import benchmark_generalization_comparison as comparison
import benchmark_teacher4_generalization as suite
from utils import gaussian_ablation as ablation
from utils import gaussian_controls as controls
from utils.gaussian_ablation_models import build_variants
from utils.teacher4_generalization import scene_job

benchmark = suite.benchmark
PROTOCOL = 'docs/gaussian_ablation.md'
EXTRA_SOURCES = comparison.EXTRA_SOURCES + (
    'tools/benchmark_gaussian_ablation.py', 'utils/gaussian_ablation.py',
    'utils/gaussian_ablation_models.py', 'utils/student4_full_benchmark.py',
    'datasets/scoredenoise/transforms.py', PROTOCOL)


def sources_for(mode):
    return EXTRA_SOURCES + (controls.EXTRA_SOURCES if mode in controls.ROSTERS else ('utils/gaussian_controls.py',))


def protocol_for(mode):
    return controls.PROTOCOL if mode in controls.ROSTERS else PROTOCOL


def roster_for(args):
    if getattr(args, 'a0', False):
        return controls.A0_MODE
    return controls.MODE if args.controls_root else ablation.MODE


def make_plan(args):
    scenes = ablation.discover_scenes(args.data_root, punet_root=args.punet_root,
                                       punet_noisy_root=args.punet_noisy_root)
    config_path = ROOT / suite.DEFAULT_CONFIG
    config, dataset_path = suite.load_config(config_path, 1)
    if config['distillation'] != benchmark.SCHEDULE:
        raise ValueError('Expected the frozen 10-to-4 schedule [0,2,5,7,10]')
    mode = roster_for(args)
    sources = sources_for(mode)
    inputs = [config_path] + ([dataset_path] if dataset_path else [])
    if mode in controls.ROSTERS:
        controls.check_eval_config(config)
        variants = controls.build_variants(args.controls_root, args.experiments_root, benchmark, mode=mode)
        inputs.extend(ROOT / controls.CONFIGS[role] for role in controls.ROSTERS[mode])
    else:
        variants = build_variants(args.experiments_root, config['model'])
    settings = dict(seed=0, device=args.device, warmup=0, repeats=1, patch_batch=1,
                    cpu_threads=int(config.get('cpu_threads', 8)), vote_times=1,
                    precision='float32, no autocast', teacher_step_size=0.3, teacher_decay=0.95,
                    student_teacher_nodes=benchmark.NODES, student_eta=1.0,
                    student_decay=benchmark.SCHEDULE['student_decay'], sigma0='nominal',
                    measure_efficiency=False, extra_source_files=list(sources),
                    source_sha256=benchmark.source_hashes(sources), **ablation.PROTOCOL)
    plan = dict(schema_version=1, benchmark_mode=mode, settings=settings,
                config_files_sha256={str(p): benchmark.sha256_file(p) for p in inputs},
                variants=variants,
                jobs=[scene_job(scene, v, config) for scene in scenes for v in variants])
    ablation.validate_plan(plan)
    return plan


def print_plan(plan):
    labels = ablation.labels(plan['benchmark_mode'])
    counts = ablation.expected_counts(plan['benchmark_mode'])
    print('PUNet Gaussian | CD/P2M x1e4 | min_triangle_area=0.0 | no SOR/projection/timing')
    for v in plan['variants']:
        print(f'{labels[v["id"]]}: {v["steps"]} steps, epoch {v["expected_epoch"]}, '
              f'{v["checkpoint"]}')
    for job in plan['jobs']:
        if job['variant']['id'] == plan['variants'][0]['id']:
            print(f'{job["points"]} / {job["noise"]:.1%}: {job["noisy_dir"]}')
    print(f'{counts["models"]} models x 8 scenes x 20 clouds = {counts["quality_rows"]} predictions. '
          'Resume unit: model + scene.', flush=True)


def run_worker(path, index):
    plan = benchmark.load_json(path)
    ablation.validate_plan(plan)
    if index is None or not 0 <= index < len(plan['jobs']):
        raise ValueError('Invalid job index')
    job = plan['jobs'][index]
    if {str(p) for p in ablation.input_paths(job)} != set(job['input_files_sha256']):
        raise ValueError('Resolved cloud or mesh paths changed after planning')
    # Shared worker validates all file hashes and the checkpoint before and after the job.
    suite.run_worker(path, index)


def check_tree(root):
    if root.is_symlink() or not (root / 'plan.json').is_file():
        raise ValueError(f'Expected an ablation result directory with plan.json: {root}')
    for path in root.rglob('*'):
        if (path.is_symlink() or (path.is_file() and path.stat().st_nlink > 1)
                or path.suffix.lower() in ('.xyz', '.off', '.pth', '.pt', '.zip')):
            raise ValueError(f'Unexpected link, data, checkpoint or archive in result directory: {path}')


def check_snapshots(root, plan, *, restore=False):
    """An interruption during initial setup can leave source/config snapshots incomplete."""
    def check(target, original, digest, source=False):
        if restore and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as f:
                f.write(original.read_bytes())
        data = target.read_bytes()
        if source:
            data = data.replace(b'\r\n', b'\n')
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f'Invalid archived source/config: {target}')

    mode = plan['benchmark_mode']
    protocol = protocol_for(mode)
    sources = plan['settings']['source_sha256']
    # Original six-model archives predate the controls module.
    legacy = mode == ablation.MODE and set(sources) == set(benchmark.SOURCES + EXTRA_SOURCES)
    if not legacy and set(sources) != set(benchmark.SOURCES + sources_for(mode)):
        raise ValueError('Unexpected source list in plan')
    for name, digest in sources.items():
        check(root / 'source' / name, ROOT / name, digest, True)
    check(root / 'measurement_protocol.md', ROOT / protocol, sources[protocol], True)
    for i, (name, digest) in enumerate(plan['config_files_sha256'].items()):
        check(root / 'configs' / f'{i}_{PureWindowsPath(name).name}', Path(name), digest)


def finish(root, plan, *, offline=False):
    check_tree(root)
    if benchmark.load_json(root / 'plan.json') != plan:
        raise ValueError('Plan changed during evaluation')
    ablation.validate_plan(plan)
    check_snapshots(root, plan)
    if plan['benchmark_mode'] in controls.ROSTERS:
        for v in plan['variants']:
            for name in benchmark.TRAIN_RECORDS:
                target = root / 'training' / v['id'] / name
                expected = v['training_record_sha256'][name]
                if not offline:
                    data = (Path(v['train_root']) / name).read_bytes()
                    if hashlib.sha256(data).hexdigest() != expected:
                        raise ValueError(f'Training records changed during evaluation: {name}')
                    if not target.exists():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        tmp = target.with_suffix(target.suffix + '.tmp')
                        tmp.write_bytes(data)
                        tmp.replace(target)
                if benchmark.sha256_file(target) != expected:
                    raise ValueError(f'Invalid archived training record: {target}')
    ablation.build_report(root, plan)


def verify_tables(result, plan):
    """Match each model, scene and cloud to the plan, including the evaluated epoch."""
    mode = plan['benchmark_mode']
    expected = {'comparison': [dict(method=label, variant=role) for role, label in ablation.labels(mode).items()],
                'summary': [], 'per_cloud': []}
    for job in plan['jobs']:
        identity = ablation.job_identity(job, mode)
        expected['summary'].append(dict(identity, checkpoint_sha256=job['variant']['checkpoint_sha256']))
        expected['per_cloud'].extend(dict(identity, name=name) for name in job['expected_names'])
    for table, records in expected.items():
        fields = tuple(records[0])
        keys = {tuple(str(record[k]) for k in fields) for record in records}
        with result.open(table + '.csv') as stream:
            rows = csv.DictReader(io.TextIOWrapper(stream, encoding='utf-8-sig'))
            actual = [tuple(row.get(k) for k in fields) for row in rows]
        if len(actual) != len(records):
            raise ValueError(f'Incomplete ZIP table: {table}.csv')
        if set(actual) != keys:
            raise ValueError(f'Duplicate or incorrect ZIP row identity: {table}.csv')


def verify_archive(archive, mode=ablation.MODE, controls_root=None):
    """Check a finished run without loading weights, writing files or starting workers."""
    with ZipFile(archive) as result:
        bad = result.testzip()
        if bad is not None:
            raise ValueError(f'ZIP integrity error: {bad}')
        files = set(result.namelist())
        if len(files) != len(result.namelist()):
            raise ValueError('Duplicate ZIP entries')
        plan = json.loads(result.read('plan.json'))
        ablation.validate_plan(plan)
        if plan['benchmark_mode'] != mode:
            raise ValueError('ZIP is from a different ablation roster')
        counts = ablation.expected_counts(mode)
        if mode in controls.ROSTERS:
            for v in plan['variants']:
                if controls_root is not None:
                    train = (controls_root / controls.FOLDERS[v['id']] / 'train').resolve()
                    checkpoint = train / Path(v['checkpoint']).name
                    if (str(train) != v['train_root'] or (checkpoint.exists()
                            and benchmark.sha256_file(checkpoint) != v['checkpoint_sha256'])):
                        raise ValueError('Existing ZIP belongs to a different training run. Choose a new output root.')
                for name in benchmark.TRAIN_RECORDS:
                    data = result.read(f'training/{v["id"]}/{name}')
                    if hashlib.sha256(data).hexdigest() != v['training_record_sha256'][name]:
                        raise ValueError(f'Invalid training record in ZIP: {name}')
        summary = json.loads(result.read('summary.json'))
        if (summary.get('complete') is not True or summary.get('counts') != counts
                or summary.get('benchmark_mode') != mode or summary.get('settings') != plan['settings']):
            raise ValueError('Unexpected or incomplete result ZIP')
        verify_tables(result, plan)
        for job in plan['jobs']:
            folder = f"{job['variant']['id']}/{job['condition']}/"
            if any(folder + name not in files for name in
                   ('manifest.json', 'summary.json', 'run.log', 'test_metrics.csv', 'timing_runs.csv')):
                raise ValueError(f'Missing ZIP records: {folder}')
    print(f'ZIP_VERIFIED=PASS\nZIP={archive}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiments_root', type=Path, default=ROOT / 'experiments')
    parser.add_argument('--controls_root', type=Path, help='Training root for B1 and A0+B3, or the --a0 pair')
    parser.add_argument('--a0', action='store_true', help='Evaluate A0+B1 and A0+B2 under --controls_root')
    parser.add_argument('--data_root', type=Path, default=ROOT / 'data')
    parser.add_argument('--punet_root', type=Path)
    parser.add_argument('--punet_noisy_root', type=Path)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--output_root', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--resume', action='store_true', help='Continue an identical plan; validate completed jobs')
    mode.add_argument('--auto_resume', action='store_true', help='Start, resume, or verify an existing result ZIP')
    mode.add_argument('--plan_only', action='store_true', help='Check paths and fingerprints without torch')
    mode.add_argument('--report_only', type=Path, help='Rebuild CSV and JSON from a complete result directory')
    mode.add_argument('--worker_plan', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--job_index', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.worker_plan is not None:
        run_worker(args.worker_plan.resolve(), args.job_index)
        return
    if args.job_index is not None or args.device < 0:
        parser.error('Invalid job index or device')
    if args.a0 and not args.controls_root and not args.report_only:
        parser.error('--a0 requires --controls_root')
    roster = roster_for(args)
    if args.output_root is None:
        args.output_root = args.experiments_root / (roster + '_v1')
    root = (args.report_only or args.output_root).expanduser()
    if root.is_symlink():
        raise ValueError(f'Refusing result directory symlink: {root}')
    root = root.resolve()
    if args.report_only:
        finish(root, benchmark.load_json(root / 'plan.json'), offline=True)
        print(f'RESULT_ROOT={root}')
        return

    archive = root.with_name(root.name + '.zip')
    if args.auto_resume:
        if archive.is_file() and not archive.is_symlink():
            print('Existing result ZIP found. Checking archive only; no new inference.', flush=True)
            verify_archive(archive, roster, args.controls_root)
            return
        args.resume = (root / 'plan.json').is_file()
    if not args.plan_only:
        for directory in (args.data_root, args.punet_root, args.punet_noisy_root):
            if directory is not None and directory.expanduser().resolve() in (root, *root.parents):
                raise ValueError('Keep the output directory outside the test data')
        for suffix in ('.zip', '.zip.tmp'):
            path = root.with_name(root.name + suffix)
            if path.is_symlink() or (path.exists() and (not path.is_file() or path.stat().st_nlink != 1)):
                raise ValueError(f'Unsafe archive path: {path}')
            if path.exists() and not (args.resume and suffix == '.zip.tmp'):
                raise FileExistsError(f'Archive already exists: {path}')
        if args.resume:
            check_tree(root)
        elif root.exists():
            raise FileExistsError(f'Choose a fresh output directory or use --resume: {root}')
    plan = make_plan(args)
    if args.resume:
        if benchmark.load_json(root / 'plan.json') != plan:
            raise ValueError('Resume requires identical checkpoints, inputs, code, config and protocol')
        check_snapshots(root, plan, restore=True)
    suite.execute_plan(args, plan, __file__, roster, protocol_for(roster), plan_printer=print_plan,
                       result_validator=ablation.validate_result, report_builder=finish)
    if not args.plan_only:
        verify_archive(archive, roster)


if __name__ == '__main__':
    main()
