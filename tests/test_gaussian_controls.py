"""CPU-only metadata and packaging tests. No real data, torch or subprocesses."""

import csv
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_gaussian_controls as runner
import test_gaussian_ablation_pipeline as original
from utils import gaussian_controls as controls

benchmark = runner.benchmark
cli = runner.evaluation


class ControlTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.experiments = Path(temp.name).resolve()
        self.root = self.experiments / 'controls'
        self.teacher = self.experiments / controls.CHECKPOINTS['teacher_10']
        self.teacher.parent.mkdir(parents=True)
        self.teacher.write_bytes(b'teacher')
        hashes = patch.dict(controls.HASHES, teacher_10=benchmark.sha256_file(self.teacher))
        hashes.start()
        self.addCleanup(hashes.stop)
        self.train = {}
        for role, parent in controls.PARENTS.items():
            local = role == 'student_local_only'
            train = self.train[role] = self.root / controls.FOLDERS[role] / 'train'
            train.mkdir(parents=True)
            cfg = runner.training_config(role)
            args = dict(epochs=1, seed=0, resume=None, stop_after_epoch=None, max_shapes=0, max_patch_batches=0)
            protocol = dict(config=cfg['endpoint_finetune'], objective='local' if local else 'local_endpoint',
                            frozen_parameters=['bias'], batchnorm_running_statistics='fixed_from_initial_student',
                            optimizer='fresh_AdamW')
            init = dict(checkpoint_sha256=controls.HASHES[parent], source_epoch=6, optimizer_state='fresh')
            manifest = dict(mode='train', arguments=args, config=cfg, schedule=benchmark.SCHEDULE,
                            checkpoint=str(self.teacher), initialization=init, endpoint_finetune_protocol=protocol,
                            source_sha256=benchmark.source_hashes())
            benchmark.write_json(train / 'manifest.json', manifest)
            benchmark.write_json(train / 'validation_manifest.json',
                                 dict(split='test', seed=2024, patches_per_cloud=4, samples=[dict(sigma0=0.01)] * 20))
            logs = [dict(epoch=i, phase='endpoint_finetune' if i else 'initial_validation',
                         frozen_buffers_verified=True, frozen_biases_verified=True, total_planned_epochs=1,
                         patches=6000 * i, val_rollout_clouds=20, val_patches=80, initial_student_epoch=6,
                         local_weight=1.0, endpoint_weight=0.0 if local else 1.0,
                         val_rollout_score=1 + i if local else 2 - i, best_epoch=0 if local else i,
                         best_val_rollout_score=1 if local else 2 - i) for i in (0, 1)]
            logs[1].update(loss_total=1 if local else 3, loss_teacher_local=1,
                           loss_teacher_endpoint=None if local else 2)
            (train / 'train.jsonl').write_text('\n'.join(map(json.dumps, logs)), encoding='utf-8')
            for name in ('ckpt-best.pth', 'ckpt-last.pth'):
                (train / name).write_bytes((role + name).encode())

    def test_configs_and_explicit_budget(self):
        controls.check_sources(benchmark)
        controls.check_eval_config(cli.suite.load_config(cli.ROOT / cli.suite.DEFAULT_CONFIG, 1)[0])
        for role in self.train:
            cfg = runner.training_config(role)
            self.assertEqual(cfg['epochs'], 3)
            self.assertEqual(cfg['endpoint_finetune']['endpoint_weight'], float(role == 'student_baseline_joint'))
            command = runner.train_command(role, self.teacher, 'initial', self.train[role], 0)
            self.assertEqual(command[command.index('--epochs') + 1], '1')
            self.assertEqual(command[command.index('--seed') + 1], '0')
            cfg['dataset']['_base_']['VAL_NUM'] = 4
            with self.assertRaises(ValueError):
                controls.check_config(role, cfg)

    def test_history_identifies_a4_local_run_by_content(self):
        base = self.experiments / 'input_ablation'
        for role, name in [('student_local_only', 'stage2/unnamed'), ('student_baseline_joint', 'B1')]:
            train = base / name / 'train'
            train.mkdir(parents=True)
            (train / 'manifest.json').write_bytes((self.train[role] / 'manifest.json').read_bytes())
        with redirect_stdout(io.StringIO()) as stream:
            runner.history(self.experiments)
        self.assertIn('unnamed', stream.getvalue())
        self.assertIn('B1 candidates=1', stream.getvalue())

    def test_check_action_is_read_only_and_routes_to_the_correct_parents(self):
        punet = self.experiments / 'punet'
        for resolution in ('10000_poisson', '30000_poisson', '50000_poisson'):
            folder = punet / 'pointclouds/train' / resolution
            folder.mkdir(parents=True)
            for number in range(40):
                (folder / f'{number}.xyz').touch()
        destination = self.experiments / 'fresh'
        args = cli.argparse.Namespace(action='check', experiments_root=self.experiments,
                                      controls_root=destination, device=0)
        with patch.object(runner, 'PUNET', punet), patch.object(cli.ablation, 'discover_scenes'), \
                patch.object(controls, 'check_inputs'), patch.object(controls, 'initial_checkpoint',
                side_effect=lambda root, role, benchmark: root / controls.CHECKPOINTS[role]), \
                patch.object(runner.subprocess, 'run', side_effect=AssertionError('Unexpected subprocess')):
            _, pending = runner.prepare(args, list(controls.LABELS))
        self.assertFalse(destination.exists())
        self.assertEqual(len(pending), 2)
        for (role, command), expected in zip(pending, ['student_before', 'student_baseline']):
            self.assertEqual(command[command.index('--config') + 1], controls.CONFIGS[role])
            initial = Path(command[command.index('--init_student_ckpt') + 1])
            self.assertEqual(initial, self.experiments / controls.CHECKPOINTS[expected])

    def test_epoch_zero_best_uses_trained_last_and_checks_actual_epoch(self):
        variants = controls.build_variants(self.root, self.experiments, benchmark)
        self.assertEqual([Path(v['checkpoint']).name for v in variants], ['ckpt-last.pth', 'ckpt-best.pth'])
        for v in variants:
            m = v['training_manifest']
            saved = dict(epoch=1, best_epoch=v['best_epoch'], best_val_rollout_score=1,
                         distillation=benchmark.SCHEDULE, model_config=m['config']['model'],
                         selection=dict(metric='val_rollout_score', value=v['validation_score'],
                                        best_epoch=v['best_epoch'], best_value=1),
                         endpoint_finetune=m['config']['endpoint_finetune'], teacher_checkpoint=m['checkpoint'],
                         endpoint_finetune_protocol=m['endpoint_finetune_protocol'], initialization=m['initialization'])
            benchmark.validate_student(saved, v)
            with self.assertRaises(ValueError):
                benchmark.validate_student(dict(saved, epoch=0), v)

    def test_wrong_parent_and_partial_run_are_rejected(self):
        path = self.train['student_baseline_joint'] / 'manifest.json'
        m = benchmark.load_json(path)
        m['initialization']['checkpoint_sha256'] = controls.HASHES['student_before']
        benchmark.write_json(path, m)
        with self.assertRaisesRegex(ValueError, 'A0\\+B3'):
            controls.build_variants(self.root, self.experiments, benchmark)
        (self.train['student_local_only'] / 'train.jsonl').write_text('', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'full one-epoch'):
            controls.build_variants(self.root, self.experiments, benchmark)

    def test_two_method_archive_and_resume(self):
        # Reuse the original fake scene worker and its deliberate second-job interruption.
        fake = original.PipelineTests()
        self.addCleanup(fake.doCleanups)
        # The old fixture replaces its six weight hashes, not our synthetic teacher.
        identities = controls.HASHES.copy()
        fake.setUp()
        options = ['--controls_root', str(self.root), '--experiments_root', str(self.experiments), '--auto_resume']
        with patch.object(controls, 'HASHES', identities), patch.object(controls, 'check_inputs'), \
                patch.object(controls, 'check_eval_config'):
            with self.assertRaises(cli.suite.subprocess.CalledProcessError):
                fake.invoke(*options)
            fake.interrupt = None
            self.assertIn('ZIP_VERIFIED=PASS', fake.invoke(*options))
            self.assertIn('ZIP_VERIFIED=PASS', fake.invoke(*options))
            self.assertEqual(fake.started, [0, 1] + list(range(1, 16)))
            fake.invoke('--report_only', str(fake.root))
            with ZipFile(fake.archive) as z:
                self.assertFalse(any(p.endswith('.pth') for p in z.namelist()))
                self.assertEqual(sum(p.startswith('training/') for p in z.namelist()), 6)
                self.assertEqual(json.loads(z.read('summary.json'))['counts']['quality_rows'], 320)
                rows = list(csv.DictReader(io.StringIO(z.read('summary.csv').decode())))
                self.assertEqual(len(rows), 16)
                self.assertEqual({(r['method'], r['checkpoint_epoch'], r['best_epoch']) for r in rows},
                                 {('B1', '1', '0'), ('A0+B3', '1', '1')})
            with self.assertRaisesRegex(ValueError, 'different training run'):
                cli.verify_archive(fake.archive, controls.MODE, self.root / 'other')
