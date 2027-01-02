"""CPU-only metadata and packaging tests. No real data, torch or subprocesses."""

import csv
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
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


class ControlFixture(unittest.TestCase):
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
        for role in self.labels:
            objective, local, endpoint = {
                'student_local_only': ('local', 1.0, 0.0),
                'student_baseline_joint': ('local_endpoint', 1.0, 1.0),
                'student_baseline_local': ('local', 1.0, 0.0),
                'student_baseline_endpoint': ('endpoint', 0.0, 1.0),
            }[role]
            train = self.train[role] = self.root / controls.FOLDERS[role] / 'train'
            train.mkdir(parents=True)
            cfg = runner.training_config(role)
            args = dict(epochs=1, seed=0, resume=None, stop_after_epoch=None, max_shapes=0, max_patch_batches=0)
            protocol = dict(config=cfg['endpoint_finetune'], objective=objective,
                            frozen_parameters=['bias'], batchnorm_running_statistics='fixed_from_initial_student',
                            optimizer='fresh_AdamW')
            parent = 'student_before' if role == 'student_local_only' else 'student_baseline'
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
                         local_weight=local, endpoint_weight=endpoint,
                         val_rollout_score=2 - i if endpoint else 1 + i, best_epoch=i if endpoint else 0,
                         best_val_rollout_score=2 - i if endpoint else 1) for i in (0, 1)]
            logs[1].update(loss_total=local + 2 * endpoint, loss_teacher_local=1 if local else None,
                           loss_teacher_endpoint=2 if endpoint else None)
            (train / 'train.jsonl').write_text('\n'.join(map(json.dumps, logs)), encoding='utf-8')
            for name in ('ckpt-best.pth', 'ckpt-last.pth'):
                (train / name).write_bytes((role + name).encode())

    def make_training_clouds(self):
        punet = self.experiments / 'punet'
        for resolution in ('10000_poisson', '30000_poisson', '50000_poisson'):
            folder = punet / 'pointclouds/train' / resolution
            folder.mkdir(parents=True)
            for number in range(40):
                (folder / f'{number}.xyz').touch()
        return punet

    def check_epoch_selection(self, variants):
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

    def check_archive_and_resume(self, mode, expected_rows, *extra):
        # Reuse the original fake scene worker and its deliberate second-job interruption.
        fake = original.PipelineTests()
        self.addCleanup(fake.doCleanups)
        # The old fixture replaces its six weight hashes, not our synthetic teacher.
        identities = controls.HASHES.copy()
        fake.setUp()
        options = ['--controls_root', str(self.root), '--experiments_root', str(self.experiments),
                   '--auto_resume', *extra]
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
                plan = json.loads(z.read('plan.json'))
                self.assertEqual(plan['benchmark_mode'], mode)
                rows = list(csv.DictReader(io.StringIO(z.read('summary.csv').decode())))
                self.assertEqual(len(rows), 16)
                self.assertEqual({(r['method'], r['checkpoint_epoch'], r['best_epoch']) for r in rows}, expected_rows)
                clouds = list(csv.DictReader(io.StringIO(z.read('per_cloud.csv').decode())))
                self.assertEqual(len({(r['method'], r['condition'], r['name']) for r in clouds}), 320)
                # A duplicated cloud replacing a missing one leaves the row count unchanged.
                lines = z.read('per_cloud.csv').splitlines(keepends=True)
                lines[-1] = lines[1]
                tables = io.BytesIO()
                with ZipFile(tables, 'w') as altered:
                    for name in ('summary.csv', 'comparison.csv'):
                        altered.writestr(name, z.read(name))
                    altered.writestr('per_cloud.csv', b''.join(lines))
                with ZipFile(tables) as altered, self.assertRaisesRegex(ValueError, 'per_cloud.csv'):
                    cli.verify_tables(altered, plan)
            with self.assertRaisesRegex(ValueError, 'different training run'):
                cli.verify_archive(fake.archive, mode, self.root / 'other')
            other_mode = controls.A0_MODE if mode == controls.MODE else controls.MODE
            with self.assertRaisesRegex(ValueError, 'different ablation roster'):
                cli.verify_archive(fake.archive, other_mode)


class ControlTests(ControlFixture):
    labels = controls.LABELS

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
        punet = self.make_training_clouds()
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
        self.check_epoch_selection(variants)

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
        self.check_archive_and_resume(controls.MODE, {('B1', '1', '0'), ('A0+B3', '1', '1')})


class A0ControlTests(ControlFixture):
    labels = controls.A0_LABELS

    def setUp(self):
        super().setUp()
        validation = self.train['student_baseline_local'] / 'validation_manifest.json'
        digest = patch.object(controls, 'VALIDATION_SHA256', benchmark.sha256_file(validation))
        digest.start()
        self.addCleanup(digest.stop)

    def invoke_runner(self, *options):
        argv = ['controls', *options, '--experiments_root', str(self.experiments)]
        with patch.object(sys, 'argv', argv), patch.dict(os.environ), redirect_stdout(io.StringIO()) as stream:
            runner.main()
        return stream.getvalue()

    def test_a0_all_runs_two_independent_objectives_and_one_evaluation(self):
        initial = self.experiments / controls.CHECKPOINTS['student_baseline']
        initial.parent.mkdir(parents=True)
        initial.write_bytes(b'only A0, no A4')
        train_root = self.experiments / 'input_ablation/gaussian_a0_controls_v1'
        result = self.experiments / 'punet_gaussian_a0_controls_v1'
        with patch.object(runner, 'PUNET', self.make_training_clouds()), \
                patch.dict(controls.HASHES, student_baseline=benchmark.sha256_file(initial)), \
                patch.object(cli.ablation, 'discover_scenes'), patch.object(controls, 'check_inputs'), \
                patch.object(controls, 'inspect_run'), patch.object(runner.subprocess, 'run') as run:
            self.assertIn('INPUT_CHECK=PASS', self.invoke_runner('check', '--a0'))
            run.assert_not_called()
            self.assertFalse(train_root.exists())
            self.assertFalse(result.exists())
            self.invoke_runner('all', '--a0')
            self.assertEqual(run.call_count, 3)
            b1, b2, evaluate = [call.args[0] for call in run.call_args_list]
            for command, folder, weights in ((b1, 'a0_b1', (1, 0)), (b2, 'a0_b2', (0, 1))):
                self.assertEqual(command[command.index('--init_student_ckpt') + 1], str(initial))
                self.assertEqual(command[command.index('--teacher_ckpt') + 1], str(self.teacher))
                self.assertEqual(command[command.index('--epochs') + 1], '1')
                self.assertEqual(command[command.index('--seed') + 1], '0')
                self.assertEqual(command[command.index('--output_dir') + 1], str(train_root / folder / 'train'))
                role = 'student_baseline_local' if folder == 'a0_b1' else 'student_baseline_endpoint'
                self.assertEqual(command[command.index('--config') + 1], controls.CONFIGS[role])
                cfg = runner.training_config(role)
                ft = cfg['endpoint_finetune']
                self.assertEqual((ft['local_weight'], ft['endpoint_weight']), weights)
                self.assertEqual(cfg['dataset']['_base_']['VAL_NUM'], 0)
                ft['local_weight'], ft['endpoint_weight'] = reversed(weights)
                with self.assertRaises(ValueError):
                    controls.check_config(role, cfg)
            self.assertIn('--a0', evaluate)
            self.assertIn('--auto_resume', evaluate)
            self.assertEqual(evaluate[evaluate.index('--controls_root') + 1], str(train_root))
            self.assertEqual(evaluate[evaluate.index('--output_root') + 1], str(result))
            run.reset_mock()
            self.invoke_runner('train', '--a0', '--method', 'A0+B2')
            self.assertEqual([call.args[0] for call in run.call_args_list], [b2])

    def test_refuse_cross_roster_methods_and_outputs(self):
        with redirect_stderr(io.StringIO()), patch.object(runner.subprocess, 'run') as run:
            for options in [('train', '--a0', '--method', 'B1'), ('train', '--method', 'A0+B2'),
                            ('all', '--a0', '--output_root', str(self.experiments / 'punet_gaussian_controls_v1')),
                            ('all', '--a0', '--controls_root',
                             str(self.experiments / 'input_ablation/gaussian_controls_v1'))]:
                with self.subTest(options=options), self.assertRaises(SystemExit):
                    self.invoke_runner(*options)
            run.assert_not_called()

    def test_a0_checkpoint_selection_and_parent_identity(self):
        variants = controls.build_variants(self.root, self.experiments, benchmark, mode=controls.A0_MODE)
        self.check_epoch_selection(variants)
        for v in variants:
            m = v['training_manifest']
            self.assertEqual(m['initialization']['checkpoint_sha256'], controls.HASHES['student_baseline'])
            m['initialization']['checkpoint_sha256'] = controls.HASHES['student_before']
            with self.assertRaises(ValueError):
                controls.check_variant(v)

    def test_both_validation_manifests_must_match_the_original_split(self):
        for train in self.train.values():
            path = train / 'validation_manifest.json'
            data = benchmark.load_json(path)
            data['samples'][0]['name'] = 'different'
            benchmark.write_json(path, data)
        with self.assertRaisesRegex(ValueError, 'validation'):
            controls.build_variants(self.root, self.experiments, benchmark, mode=controls.A0_MODE)

    def test_reject_inactive_loss_or_swapped_objective(self):
        for role, field in [('student_baseline_local', 'loss_teacher_endpoint'),
                            ('student_baseline_endpoint', 'loss_teacher_local')]:
            path = self.train[role] / 'train.jsonl'
            lines = path.read_text(encoding='utf-8').splitlines()
            for change in ({field: 0}, {'local_weight': 1, 'endpoint_weight': 1}, {'patches': 5992}):
                with self.subTest(role=role, change=change):
                    last = dict(json.loads(lines[1]), **change)
                    path.write_text(lines[0] + '\n' + json.dumps(last), encoding='utf-8')
                    with self.assertRaises(ValueError):
                        controls.inspect_run(self.root, role, self.teacher, benchmark)

    def test_a0_archive_and_resume(self):
        self.check_archive_and_resume(controls.A0_MODE, {('A0+B1', '1', '0'), ('A0+B2', '1', '1')}, '--a0')
