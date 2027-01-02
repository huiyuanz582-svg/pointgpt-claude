"""Train and evaluate one pair of PUNet controls. Use --a0 for A0+B1 and A0+B2."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / 'tools'):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import benchmark_gaussian_ablation as evaluation
from utils import gaussian_controls as controls

benchmark = evaluation.benchmark
PUNET = ROOT / 'data/ScoreDenoise/PUNet'
NOISY = ROOT / 'data/ScoreDenoise/examples/pointclouds/test'
TRAIN_ROOTS = {controls.MODE: 'input_ablation/gaussian_controls_v1',
               controls.A0_MODE: 'input_ablation/gaussian_a0_controls_v1'}


def training_config(role):
    import yaml
    cfg = yaml.safe_load((ROOT / controls.CONFIGS[role]).read_text(encoding='utf-8-sig'))
    if cfg['dataset']['_base_'] != controls.DATASET:
        raise ValueError('Use the original ScoreDenoise dataset configuration')
    cfg['dataset']['_base_'] = yaml.safe_load((ROOT / controls.DATASET).read_text(encoding='utf-8-sig'))
    controls.check_config(role, cfg)
    return cfg


def train_command(role, teacher, initial, output, device):
    return [sys.executable, '-u', 'tools/runner_distill.py', '--mode', 'train',
            '--config', controls.CONFIGS[role], '--teacher_ckpt', str(teacher),
            '--init_student_ckpt', str(initial), '--epochs', '1', '--output_dir', str(output),
            '--device', str(device), '--seed', '0']


def history(experiments):
    """Check both pre-migration and stage2 training folders by objective, not run name."""
    base = experiments / 'input_ablation'
    scanned = matches = 0
    for folder in (base, base / 'stage2'):
        for path in sorted(folder.glob('*/train/manifest.json')):
            try:
                manifest = benchmark.load_json(path)
                scanned += 1
                config = manifest.get('config') or {}
                ft = config.get('endpoint_finetune') or {}
                init = manifest.get('initialization') or {}
                if (init.get('checkpoint_sha256') != controls.HASHES['student_before']
                        or ft.get('local_weight') != 1.0 or ft.get('endpoint_weight') != 0.0):
                    continue
                args = manifest.get('arguments') or {}
                epochs = args.get('epochs') or config.get('epochs')
                train = path.parent
                matches += 1
                files = [p.name for p in train.glob('ckpt-*.pth')]
                print(f'[B1 candidate] {train} seed={args.get("seed")} epochs={epochs} '
                      f'log={(train / "train.jsonl").is_file()} checkpoints={files}')
            except (OSError, TypeError, ValueError, AttributeError) as error:
                print(f'[unreadable] {path}: {error}')
    print(f'Historical input_ablation and stage2 manifests read={scanned}, B1 candidates={matches}')


def prepare(args, roles):
    """Check both runs before starting the first one, sharing only the initial weights."""
    mode = controls.A0_MODE if getattr(args, 'a0', False) else controls.MODE
    controls.check_sources(benchmark)
    teacher = controls.initial_checkpoint(args.experiments_root, 'teacher_10', benchmark)
    pending = []
    initial_weights = {}
    if args.action in ('all', 'check'):
        benchmark.source_hashes(evaluation.sources_for(mode))
        config, _ = evaluation.suite.load_config(ROOT / evaluation.suite.DEFAULT_CONFIG, 1)
        controls.check_eval_config(config)
        scenes = evaluation.ablation.discover_scenes(ROOT / 'data', punet_root=PUNET, punet_noisy_root=NOISY)
        controls.check_inputs(scenes)
    for role in roles:
        cfg = training_config(role)
        parent = controls.PARENTS[role]
        if parent not in initial_weights:
            initial_weights[parent] = controls.initial_checkpoint(args.experiments_root, parent, benchmark)
        initial = initial_weights[parent]
        output = args.controls_root / controls.FOLDERS[role] / 'train'
        if output.resolve() != output:
            raise ValueError(f'Refusing redirected training directory: {output}')
        label = controls.ROSTERS[mode][role]
        print(f'{label}: {parent} epoch 6, {cfg["endpoint_finetune"]}, epochs=1, seed=0, output={output}')
        if output.exists():
            # A partially written directory must never be treated as a new run.
            try:
                v = controls.inspect_run(args.controls_root, role, teacher, benchmark)
            except (OSError, ValueError, KeyError, TypeError) as error:
                raise RuntimeError(f'Incomplete or invalid run. Preserving {output}: {error}') from error
            print(f'[completed] {label}: {v["checkpoint"]} SHA256={v["checkpoint_sha256"]}')
        else:
            pending.append((role, train_command(role, teacher, initial, output, args.device)))
    for resolution in cfg['dataset']['_base_']['RESOLUTIONS']:
        directory = PUNET / 'pointclouds/train' / resolution
        if len(list(directory.glob('*.xyz'))) != 40:
            raise ValueError(f'Expected the original 40 PUNet training clouds at {directory}')
    return teacher, pending


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['check', 'train', 'evaluate', 'all'])
    parser.add_argument('--a0', action='store_true',
                        help='Only A0+B1 and A0+B2, both initialized from A0 epoch 6 (default: B1 and A0+B3)')
    parser.add_argument('--method', choices=tuple(controls.METHODS.values()),
                        help='Optional single method for train or check')
    parser.add_argument('--experiments_root', type=Path, default=ROOT / 'experiments')
    parser.add_argument('--controls_root', type=Path, help='Parent of the selected training directories')
    parser.add_argument('--output_root', type=Path, help='Evaluation directory, separate from training')
    parser.add_argument('--device', type=int, default=0)
    args = parser.parse_args()
    mode = controls.A0_MODE if args.a0 else controls.MODE
    labels = controls.ROSTERS[mode]
    if args.device < 0 or (args.method and args.action not in ('train', 'check')):
        parser.error('Device must be nonnegative. --method is only for train or check.')
    if args.method and args.method not in labels.values():
        parser.error('Use --a0 for A0+B1 and A0+B2 only. Omit it for B1 and A0+B3.')
    args.experiments_root = args.experiments_root.expanduser().resolve()
    args.controls_root = (args.controls_root or args.experiments_root / TRAIN_ROOTS[mode]).expanduser()
    result = (args.output_root or args.experiments_root / (mode + '_v1')).expanduser()
    other = controls.MODE if args.a0 else controls.A0_MODE
    protected = ((ROOT / 'data').resolve(), args.experiments_root / 'punet_gaussian_ablation_v1',
                 args.experiments_root / 'input_ablation/stage2',
                 args.experiments_root / TRAIN_ROOTS[other], args.experiments_root / (other + '_v1'))
    for path in (result, args.controls_root):
        if path.is_symlink() or any(p in (path.resolve(), *path.resolve().parents) for p in protected):
            parser.error(f'Keep outputs outside the data and historical experiments: {path}')
    args.controls_root, result = args.controls_root.resolve(), result.resolve()
    if result == args.controls_root or result in args.controls_root.parents or args.controls_root in result.parents:
        parser.error('Keep training, additional results and the original six-model results separate')
    os.environ['PUNET_MESH_ROOT'] = str(PUNET / 'meshes')
    archive = result.with_name(result.name + '.zip')
    if args.action in ('all', 'evaluate') and archive.is_file() and not archive.is_symlink():
        print('Checking existing archive, skipping training and inference.', flush=True)
        evaluation.verify_archive(archive, mode, args.controls_root)
        return
    if args.action != 'evaluate':
        if args.action == 'check' and not args.a0:
            history(args.experiments_root)
        roles = [role for role, label in labels.items() if args.method in (None, label)]
        teacher, pending = prepare(args, roles)
        if args.action == 'check':
            print('INPUT_CHECK=PASS (no model loaded, no training or evaluation)')
            return
        for role, command in pending:
            print(f'[train] {labels[role]}', flush=True)
            subprocess.run(command, cwd=ROOT, check=True)
            controls.inspect_run(args.controls_root, role, teacher, benchmark)
    if args.action in ('all', 'evaluate'):
        subprocess.run([sys.executable, '-u', 'tools/benchmark_gaussian_ablation.py',
                        *(['--a0'] if args.a0 else []),
                        '--experiments_root', str(args.experiments_root), '--controls_root', str(args.controls_root),
                        '--punet_root', str(PUNET), '--punet_noisy_root', str(NOISY),
                        '--output_root', str(result), '--device', str(args.device), '--auto_resume'],
                       cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
