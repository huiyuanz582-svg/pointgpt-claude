"""Identities and provenance for the two independent pairs of PUNet controls."""

import hashlib
import json
import math
from pathlib import Path

from utils.gaussian_ablation_models import CHECKPOINTS, HASHES


MODE = 'punet_gaussian_controls'
A0_MODE = 'punet_gaussian_a0_controls'
LABELS = {'student_local_only': 'B1', 'student_baseline_joint': 'A0+B3'}
A0_LABELS = {'student_baseline_local': 'A0+B1', 'student_baseline_endpoint': 'A0+B2'}
ROSTERS = {MODE: LABELS, A0_MODE: A0_LABELS}
METHODS = {**LABELS, **A0_LABELS}
PARENTS = {'student_local_only': 'student_before', 'student_baseline_joint': 'student_baseline',
           'student_baseline_local': 'student_baseline', 'student_baseline_endpoint': 'student_baseline'}
FOLDERS = {role: label.lower().replace('+', '_') for role, label in METHODS.items()}
OBJECTIVES = {'student_local_only': 'local', 'student_baseline_joint': 'local_endpoint',
              'student_baseline_local': 'local', 'student_baseline_endpoint': 'endpoint'}
WEIGHTS = {'local': (1.0, 0.0), 'local_endpoint': (1.0, 1.0), 'endpoint': (0.0, 1.0)}
# Use explicit weights for endpoint-only runs so the trainer records both
# objective weights and inactive losses in the same format as the other runs.
_CONFIG_NAMES = {'local': 'local', 'local_endpoint': 'local_endpoint', 'endpoint': 'endpoint_only'}
CONFIGS = {role: f'cfgs/PointGPT-L/distill_10to4_{_CONFIG_NAMES[obj]}_finetune.yaml'
           for role, obj in OBJECTIVES.items()}
DATASET = 'cfgs/dataset_configs/ScoreDenoise.yaml'
PROTOCOL = 'docs/gaussian_controls.md'
EXTRA_SOURCES = ('tools/run_gaussian_controls.py', 'utils/gaussian_controls.py', PROTOCOL)

# From punet_gaussian_ablation_v1/plan.json, B3's resolved config and training
# sources. Normalize only the two objective weights before comparing the full config.
B3_CONFIG = '6a40f13a3b1c2665888cff9faa5d6a3bf58586eef17de5166ba40bf98436b4a1'
B3_SOURCES = '393c917dd5f3ae1d471cdb01daffc37327e40398d137b9ddeaa730298f9e737e'
TEST_INPUTS = '70543547b689dec8c86139dae402d76777070c469f46da5c07b34d0ba324a700'
EVAL_CONFIG = '0692887fb17ffd78a41e8f1b334a99432cc688317fe74f0b467f8da8bf7a4b7e'
# Same file in B2, B3, B1 and A0+B3, including the 20 names and 80 patch centers.
VALIDATION_SHA256 = '9effda0e48716fd5a1638449b8f7692415758047e673538a7289286cdc1693b0'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def check_config(role, config):
    ft = config['endpoint_finetune']
    weights = ft.get('local_weight'), ft.get('endpoint_weight')
    normalized = dict(config, endpoint_finetune=dict(ft, local_weight=1.0, endpoint_weight=1.0))
    if (weights != WEIGHTS[OBJECTIVES[role]] or any(isinstance(w, bool) for w in weights)
            or digest(normalized) != B3_CONFIG):
        raise ValueError(f'{METHODS[role]}: wrong loss weights or changed historical training config')


def check_eval_config(config):
    if digest(config) != EVAL_CONFIG:
        raise ValueError('Resolved inference config differs from punet_gaussian_ablation_v1')


def check_inputs(scenes):
    # Fingerprint cloud/mesh content and assignment, independent of mount paths.
    def key(scene, name):
        path = Path(name)
        return ('noisy' if path.parent == Path(scene['noisy_dir']) else 'reference', path.name)

    values = [[s['condition'], sorted((key(s, name), sha) for name, sha in s['input_files_sha256'].items())]
              for s in scenes]
    if digest(values) != TEST_INPUTS:
        raise ValueError('PUNet inputs differ from the eight scenes in punet_gaussian_ablation_v1')


def check_sources(benchmark):
    current = benchmark.source_hashes()
    if digest({name: current[name] for name in benchmark.JOINT_TRAINING_SOURCES}) != B3_SOURCES:
        raise ValueError('Training implementation differs from the original B3 run')


def initial_checkpoint(experiments, role, benchmark):
    path = (experiments / CHECKPOINTS[role]).resolve()
    if benchmark.sha256_file(path) != HASHES[role]:
        raise ValueError(f'{role}: unexpected checkpoint SHA256: {path}')
    return path


def check_variant(v):
    """Also usable offline on archived plans, without loading a checkpoint."""
    role = v['id']
    manifest = v['training_manifest']
    check_config(role, manifest['config'])
    init = manifest['initialization']
    args = manifest['arguments']
    protocol = manifest['endpoint_finetune_protocol']
    ft = manifest['config']['endpoint_finetune']
    if (role in A0_LABELS
            and v['training_record_sha256']['validation_manifest.json'] != VALIDATION_SHA256):
        raise ValueError(f'{METHODS[role]}: validation inputs differ from A0+B3')
    if (manifest['mode'] != 'train' or manifest['schedule'] != manifest['config']['distillation']
            or init['checkpoint_sha256'] != HASHES[PARENTS[role]] or init['source_epoch'] != 6
            or init['optimizer_state'] != 'fresh' or v['teacher_sha256'] != HASHES['teacher_10']
            or args['seed'] != 0 or args['epochs'] != 1 or args['resume'] or args['stop_after_epoch']
            or args['max_shapes'] or args['max_patch_batches']
            or protocol['config'] != ft or protocol['objective'] != OBJECTIVES[role]
            or protocol['batchnorm_running_statistics'] != 'fixed_from_initial_student'
            or not protocol['frozen_parameters'] or protocol['optimizer'] != 'fresh_AdamW'
            or v['checkpoint_validation'] != 'controls_epoch1' or v['epoch'] != 1
            or v['expected_epoch'] != 1 or v['best_epoch'] not in (0, 1)
            or Path(v['checkpoint']).name != ('ckpt-best.pth' if v['best_epoch'] else 'ckpt-last.pth')
            or len(v['checkpoint_sha256']) != 64 or v['checkpoint_sha256'] in HASHES.values()):
        raise ValueError(f'{METHODS[role]}: wrong training source, objective, budget or checkpoint')


def inspect_run(root, role, teacher, benchmark):
    """Reject partial runs and preserve the epoch-0 selection in the result."""
    train = (root / FOLDERS[role] / 'train').resolve()
    manifest = benchmark.load_json(train / 'manifest.json')
    if Path(manifest['checkpoint']).resolve() != teacher:
        raise ValueError(f'Wrong Teacher checkpoint in {train}')
    sources = benchmark.source_hashes()
    for name in benchmark.JOINT_TRAINING_SOURCES:
        if manifest['source_sha256'].get(name) not in (sources[name], benchmark.sha256_file(benchmark.ROOT / name)):
            raise ValueError(f'Training source mismatch: {name}')
    val = benchmark.load_json(train / 'validation_manifest.json')
    if (val['split'] != 'test' or val['seed'] != 2024 or val['patches_per_cloud'] != 4
            or len(val['samples']) != 20 or any(s['sigma0'] != 0.01 for s in val['samples'])):
        raise ValueError(f'Expected the historical 10K/1% validation protocol: {train}')
    logs = [json.loads(line) for line in (train / 'train.jsonl').read_text(encoding='utf-8').splitlines()
            if line.strip()]
    weights = WEIGHTS[OBJECTIVES[role]]
    if ([r['epoch'] for r in logs] != [0, 1] or logs[0]['phase'] != 'initial_validation'
            or logs[1]['phase'] != 'endpoint_finetune' or logs[1]['patches'] != 6000
            or any(not r['frozen_buffers_verified'] or not r['frozen_biases_verified']
                   or r['val_rollout_clouds'] != 20 or r['val_patches'] != 80
                   or r['initial_student_epoch'] != 6 or r['total_planned_epochs'] != 1
                   or (r['local_weight'], r['endpoint_weight']) != weights
                   or not math.isfinite(r['val_rollout_score']) for r in logs)):
        raise ValueError(f'Expected initial validation and a full one-epoch fine-tune: {train}')
    best = min(logs, key=lambda r: r['val_rollout_score'])
    last = logs[-1]
    losses = last['loss_teacher_local'], last['loss_teacher_endpoint']
    for weight, loss in zip(weights, losses):
        if (loss is None) != (weight == 0) or (loss is not None and not math.isfinite(loss)):
            raise ValueError(f'Inconsistent active losses: {train}')
    total = sum(w * loss for w, loss in zip(weights, losses) if w)
    if (last['best_epoch'] != best['epoch'] or last['best_val_rollout_score'] != best['val_rollout_score']
            or not math.isclose(last['loss_total'], total, rel_tol=1e-5)):
        raise ValueError(f'Inconsistent best tracking or active losses: {train}')
    checkpoint = train / ('ckpt-best.pth' if best['epoch'] == 1 else 'ckpt-last.pth')
    if best['epoch'] == 0:
        print(f'WARNING: {METHODS[role]} validation selected epoch 0. Evaluating trained epoch 1 (last).')
    variant = dict(id=role, kind='student', steps=4, train_root=str(train),
                   checkpoint=str(checkpoint), checkpoint_sha256=benchmark.sha256_file(checkpoint),
                   checkpoint_validation='controls_epoch1', teacher_sha256=HASHES['teacher_10'],
                   epoch=1, expected_epoch=1, planned_epochs=1, validation_score=last['val_rollout_score'],
                   best_epoch=best['epoch'], best_validation_score=best['val_rollout_score'],
                   training_manifest=manifest,
                   training_record_sha256={n: benchmark.sha256_file(train / n) for n in benchmark.TRAIN_RECORDS})
    check_variant(variant)
    return variant


def build_variants(root, experiments, benchmark, mode=MODE):
    check_sources(benchmark)
    teacher = initial_checkpoint(experiments, 'teacher_10', benchmark)
    variants = [inspect_run(root, role, teacher, benchmark) for role in ROSTERS[mode]]
    if len({v['training_record_sha256']['validation_manifest.json'] for v in variants}) != 1:
        raise ValueError('The controls did not use identical validation inputs')
    return variants
