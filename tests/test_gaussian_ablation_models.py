"""Exercise the ablation checkpoint records with synthetic files and no torch."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import benchmark_teacher10_six as benchmark
from utils import gaussian_ablation_models as models


class FrozenModelsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = {'NAME': 'PointTransformer'}
        hashes = {}
        for role, name in models.CHECKPOINTS.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(name.encode())
            hashes[role] = benchmark.sha256_file(path)
        patcher = patch.dict(models.HASHES, hashes)
        patcher.start()
        self.addCleanup(patcher.stop)
        sources = benchmark.source_hashes()
        for role in ('student_before', 'student_ft1', 'student_local_endpoint'):
            before = role == 'student_before'
            train = (self.root / models.CHECKPOINTS[role]).parent
            cfg = dict(model=self.model, sor_enable=False, epochs=20 if before else 3,
                       dataset={'_base_': {'DATASET': 'PUNet'}})
            m = dict(mode='train', config=cfg, schedule=benchmark.SCHEDULE,
                     arguments={'epochs': None if before else 1}, source_sha256=sources,
                     checkpoint='/workspace/experiments/L_consistency_plus/ckpt-best.pth')
            if before:
                cfg.update(training_input=dict(type='scheduled_rollout', student_target='teacher_from_student_input'),
                           teacher_endpoint=dict(mask_pre_bn_conv_bias=True))
            else:
                ft = cfg['endpoint_finetune'] = dict(freeze_pre_bn_conv_bias=True)
                protocol = m['endpoint_finetune_protocol'] = dict(
                    config=ft, batchnorm_running_statistics='fixed_from_initial_student', frozen_parameters=['bias'])
                m['initialization'] = dict(checkpoint='/old/location', source_epoch=6,
                                           checkpoint_sha256=hashes['student_before'])
                if role == 'student_ft1':
                    protocol.update(target='cached_teacher_T10_from_same_noisy_T0', loss_weight=1.0)
                else:
                    ft.update(local_weight=1.0, endpoint_weight=1.0)
                    protocol['objective'] = 'local_endpoint'
            best = 6 if before else 1
            logs = [dict(epoch=i, phase='initial_validation' if not i else 'train',
                         val_rollout_score=abs(i-best) + 1, best_epoch=min(i, best),
                         frozen_buffers_verified=True, frozen_biases_verified=True)
                    for i in (range(1, 21) if before else (0, 1))]
            (train / 'manifest.json').write_text(json.dumps(m), encoding='utf-8')
            (train / 'validation_manifest.json').write_text('{}', encoding='utf-8')
            (train / 'train.jsonl').write_text('\n'.join(map(json.dumps, logs)), encoding='utf-8')

    def test_five_files_six_variants_and_shared_worker_metadata(self):
        variants = models.build_variants(self.root, self.model)
        self.assertEqual(tuple(v['id'] for v in variants), models.MODELS)
        self.assertEqual([v['expected_epoch'] for v in variants], [95, 95, 6, 6, 1, 1])
        self.assertEqual([v['steps'] for v in variants], [10, 4, 4, 4, 4, 4])
        self.assertEqual(len({v['checkpoint_sha256'] for v in variants}), 5)
        for v in variants[2:]:
            epoch = v['expected_epoch']
            saved = dict(epoch=epoch, best_epoch=epoch, model_config=self.model, distillation=benchmark.SCHEDULE,
                         base_model={'step_condition.weight': 0}, selection=dict(metric='val_rollout_score', value=1))
            if 'training_manifest' in v:
                m = v['training_manifest']
                saved.update(m['config'], teacher_checkpoint=m['checkpoint'],
                             endpoint_finetune_protocol=m.get('endpoint_finetune_protocol'),
                             initialization=m.get('initialization'))
            benchmark.validate_student(saved, v)

    def test_wrong_parent_rejected_even_when_source_epoch_is_six(self):
        p = (self.root / models.CHECKPOINTS['student_ft1']).parent / 'manifest.json'
        data = benchmark.load_json(p)
        data['initialization']['checkpoint_sha256'] = models.HASHES['student_baseline']
        p.write_text(json.dumps(data), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'A4 best6'):
            models.build_variants(self.root, self.model)

    def test_modified_checkpoint_fails_before_inference(self):
        (self.root / models.CHECKPOINTS['student_before']).write_bytes(b'wrong')
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            models.build_variants(self.root, self.model)
