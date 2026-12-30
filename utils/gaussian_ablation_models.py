"""Frozen identities for the six PUNet Gaussian ablation variants.

The coordinator imports the standalone tools modules only during planning.
Offline reports can inspect the identities without torch or the training tree.
"""

from pathlib import Path


MODELS = ('teacher_10', 'teacher_4', 'student_baseline', 'student_before',
          'student_ft1', 'student_local_endpoint')
_STAGE2 = 'input_ablation/stage2/'
_TEACHER = 'L_consistency_plus/ckpt-best.pth'
CHECKPOINTS = {
    'teacher_10': _TEACHER,
    'teacher_4': _TEACHER,
    'student_baseline': _STAGE2 + 'basic_10to4_seed0_20261118_084517_40/train/ckpt-best.pth',
    'student_before': _STAGE2 + 'mixed_10to4_endpoint_masked_seed0_20261112_075942_40/train/ckpt-best.pth',
    'student_ft1': _STAGE2 + 'mixed_10to4_endpoint_finetune_1epoch_seed0_20261117_032429_40/train/ckpt-best.pth',
    'student_local_endpoint': _STAGE2 + 'mixed_10to4_local_endpoint_finetune_1epoch_seed0_20261118_035447_40/train/ckpt-best.pth',
}
_TEACHER_HASH = 'b02b7a1acfc8b2345cc33cbb7ff99ddd15ae53042fb94a9a1e722d760b4c730d'
HASHES = {
    'teacher_10': _TEACHER_HASH,
    'teacher_4': _TEACHER_HASH,
    'student_baseline': '19b09fd485092c02c208dd59eb834f888035c2da231216ebe1895d6230a92403',
    'student_before': '7d89bd348fbd1ebc1a7e7eca17ef374b4205a5b4c39d1679d330812bfdec7947',
    'student_ft1': 'b8ac612f8a0695c8a30aa312041dfdbccc98c8637c4b4fd5b42cdfdf719237c4',
    'student_local_endpoint': '94da5dd125e92bec221bb3a9a72b0896ca48eaef86c05bd057516517950e5a12',
}
EXPECTED_EPOCHS = dict(teacher_10=95, teacher_4=95, student_baseline=6,
                       student_before=6, student_ft1=1, student_local_endpoint=1)


def _check_student(variant, model_config):
    """Check the training objective in addition to the worker's checkpoint validation."""
    role = variant['id']
    manifest = variant['training_manifest']
    config = manifest['config']
    if (variant['checkpoint_sha256'] != HASHES[role]
            or variant['epoch'] != EXPECTED_EPOCHS[role] or config['model'] != model_config):
        raise ValueError(f'{role}: frozen SHA256, selected epoch or PointGPT configuration mismatch')
    if role == 'student_before':
        training = config.get('training_input') or {}
        if (training.get('type') != 'scheduled_rollout'
                or training.get('student_target') != 'teacher_from_student_input'
                or (config.get('teacher_endpoint') or {}).get('mask_pre_bn_conv_bias') is not True):
            raise ValueError('A4 requires mixed state-matched supervision and masked endpoint gradients')
        return

    # The stored absolute initialization path predates the move into stage2/.
    init = manifest['initialization']
    if (init.get('checkpoint_sha256') != HASHES['student_before']
            or init.get('source_epoch') != EXPECTED_EPOCHS['student_before']):
        raise ValueError(f'{role}: fine-tuning must start from the exact A4 best6 checkpoint')
    ft = config['endpoint_finetune']
    protocol = manifest['endpoint_finetune_protocol']
    if (ft.get('freeze_pre_bn_conv_bias') is not True or protocol.get('config') != ft
            or protocol.get('batchnorm_running_statistics') != 'fixed_from_initial_student'):
        raise ValueError(f'{role}: inconsistent frozen-state protocol')
    if role == 'student_ft1':
        # The original B2 checkpoint predates explicit local/endpoint weights.
        if (protocol.get('target') != 'cached_teacher_T10_from_same_noisy_T0'
                or protocol.get('loss_weight') != 1.0 or ft.get('local_weight', 0.0) != 0.0
                or ft.get('endpoint_weight', 1.0) != 1.0):
            raise ValueError('B2 requires endpoint-only fine-tuning')
    elif (protocol.get('objective') != 'local_endpoint'
          or ft.get('local_weight') != 1.0 or ft.get('endpoint_weight') != 1.0):
        raise ValueError('B3 requires joint local and endpoint weights of 1.0 each')


def build_variants(experiments_root, model_config):
    """Resolve the inventory under experiments/ and construct shared-worker variants."""
    import benchmark_generalization_comparison as comparison

    benchmark = comparison.benchmark
    root = Path(experiments_root).expanduser().resolve()
    teacher = (root / CHECKPOINTS['teacher_10']).resolve()
    teacher_hash = benchmark.sha256_file(teacher)
    if teacher_hash != HASHES['teacher_10']:
        raise ValueError(f'Teacher checkpoint SHA256 mismatch: {teacher}')
    variants = [dict(id=role, kind='teacher', steps=steps, checkpoint=str(teacher),
                     checkpoint_sha256=teacher_hash, expected_epoch=EXPECTED_EPOCHS[role])
                for role, steps in (('teacher_10', 10), ('teacher_4', 4))]
    # A0 omits default teacher-forcing metadata from the binary checkpoint.
    # The existing fixed_10to4 loader handles that exact case.
    role = 'student_baseline'
    variants.append(comparison.student_variant(root / CHECKPOINTS[role], role, HASHES[role],
                                               EXPECTED_EPOCHS[role], model_config))
    sources = benchmark.source_hashes()
    for role in ('student_before', 'student_ft1', 'student_local_endpoint'):
        train_root = (root / CHECKPOINTS[role]).parent
        variant = benchmark.inspect_training(train_root, role, sources)
        _check_student(variant, model_config)
        variant['expected_epoch'] = EXPECTED_EPOCHS[role]
        variants.append(variant)
    return variants
