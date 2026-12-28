"""CPU-only checks for the aligned-noise entry point and archive boundary."""

from argparse import Namespace
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import benchmark_aligned_noise as cli
from utils.denoise_benchmark_report import write_json
from utils.noise_calibration import ABD_SCENES, QUALITY_ONLY


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.output = self.root / 'run'
        self.dataset = self.root / 'run_dataset'
        self.punet = self.root / 'data/ScoreDenoise/PUNet'
        for directory in ('pointclouds/test', 'meshes/test'):
            (self.punet / directory).mkdir(parents=True)
        self.args = Namespace(data_root=self.root / 'data', output_root=self.output, resume=False,
                              prepare_only=False, device=0,
                              teacher_ckpt=self.root / 't', vanilla_ckpt=self.root / 'v',
                              method_ckpt=self.root / 'm')

    def test_fresh_run_and_resume_do_not_overwrite_data_or_results(self):
        self.assertEqual(cli.output_paths(self.args, self.punet), (self.output, self.dataset))
        for path in (self.punet / 'new', self.root / 'data/other-noise/new'):
            with self.assertRaises(ValueError):
                cli.output_paths(Namespace(**dict(vars(self.args), output_root=path)), self.punet)
            self.assertFalse(path.exists())
        self.dataset.mkdir()
        with self.assertRaises(FileExistsError):
            cli.output_paths(self.args, self.punet)
        self.args.resume = True
        self.assertEqual(cli.output_paths(self.args, self.punet), (self.output, self.dataset))
        (self.root / 'run.zip').write_bytes(b'old archive')
        with self.assertRaises(FileExistsError):
            cli.output_paths(self.args, self.punet)
        self.args.prepare_only = True
        self.assertEqual(cli.output_paths(self.args, self.punet), (self.output, self.dataset))
        self.output.mkdir()
        write_json(self.output / 'plan.json', dict(benchmark_mode='noise_calibration'))
        with self.assertRaises(ValueError):
            cli.output_paths(self.args, self.punet)

    def test_failed_audit_never_reaches_checkpoint_or_model(self):
        argv = ['aligned', '--punet_root', str(self.punet), '--output_root', str(self.output)]
        with patch.object(sys, 'argv', argv), patch.object(cli.os, 'chdir'), patch(
                'utils.aligned_noise_data.prepare_dataset', side_effect=ValueError('bad audit')), patch.object(
                cli, 'make_plan') as make, patch.object(cli.suite, 'execute_plan') as execute:
            with self.assertRaisesRegex(ValueError, 'bad audit'):
                cli.main()
            make.assert_not_called()
            execute.assert_not_called()

    def test_prepare_then_start_and_resume_use_the_same_paths(self):
        argv = ['aligned', '--punet_root', str(self.punet), '--output_root', str(self.output)]
        plan = self.synthetic_plan()
        with patch.object(cli.os, 'chdir'), patch.object(cli, 'prepare', return_value=([], 'digest')), \
                patch.object(cli, 'make_plan', return_value=plan) as make, \
                patch.object(cli.suite, 'execute_plan') as execute:
            with patch.object(sys, 'argv', argv + ['--resume', '--prepare_only']):
                cli.main()
                make.assert_not_called()
                execute.assert_not_called()
            with patch.object(sys, 'argv', argv + ['--resume']):
                cli.main()
                first = execute.call_args[0][0]
                self.assertEqual(first.output_root, self.output)
                self.assertFalse(first.resume)
                self.output.mkdir()
                write_json(self.output / 'plan.json', plan)
                cli.main()
                self.assertTrue(execute.call_args[0][0].resume)
                cli.check_snapshots(self.output, plan)
                write_json(self.output / 'plan.json', dict(plan, jobs=plan['jobs'][:-1]))
                with self.assertRaisesRegex(ValueError, 'identical'):
                    cli.main()
                self.assertEqual(execute.call_count, 2)

    def synthetic_plan(self):
        names = [f'cloud{i:02}' for i in range(20)]
        scenes, hashes = [], {}
        for family, n, s in ABD_SCENES:
            condition = f'{family}__{n}_poisson_{s:g}'
            paths = [f'{base}/{name}.{ext}' for name in names for base, ext in
                     ((condition, 'xyz'), (str(n), 'xyz'), ('test', 'off'))]
            files = dict.fromkeys(paths, 'a' * 64)
            hashes.update(files)
            scenes.append(dict(condition=condition, dataset=family, points=n, noise=s, expected_names=names,
                               expected_clouds=20, input_files_sha256=files, clean_root='clean',
                               noisy_dir=condition, mesh_root='mesh', **QUALITY_ONLY))
        self.dataset.mkdir()
        for name in cli.REPORTS:
            (self.dataset / name).write_text('fixture', encoding='utf-8')
        write_json(self.dataset / 'manifest.json', dict(
            schema_version=1, seed=0, passed=True, scene_count=24, pair_count=480, input_files_sha256=hashes,
            reports_sha256={name: cli.benchmark.sha256_file(self.dataset / name) for name in cli.REPORTS}))
        digest = cli.verify_audit(self.dataset, scenes)
        paths = [self.args.teacher_ckpt, self.args.vanilla_ckpt, self.args.method_ckpt]
        for path in paths:
            path.write_bytes(path.name.encode())
        teacher, vanilla, method = [cli.benchmark.sha256_file(p) for p in paths]
        with patch.multiple(cli.comparison, TEACHER_SHA256=teacher, VANILLA_SHA256=vanilla,
                            METHOD_SHA256=method), patch.dict(
                cli.CHECKPOINTS, teacher_10=teacher, teacher_4=teacher, student_baseline=vanilla,
                student_local_endpoint=method):
            return cli.make_plan(self.args, scenes, digest)

    def test_plan_and_saved_audit_are_bound_to_every_input(self):
        plan = self.synthetic_plan()
        self.assertEqual(json.loads(json.dumps(plan)), plan)
        jobs = plan['jobs']
        self.assertEqual(len(jobs), 96)
        for position in range(4):
            self.assertEqual(Counter(j['variant']['id'] for j in jobs[position::4]),
                             dict.fromkeys(cli.CHECKPOINTS, 6))
        for job in jobs:
            self.assertTrue(job['measure_efficiency'])
            self.assertNotIn('calibration', job)
            self.assertEqual(job['config']['dataset']['_base_']['TEST_NOISE'], job['noise'])
        cli.verify_audit(self.dataset, jobs, plan['settings']['audit_manifest_sha256'])
        jobs[0]['input_files_sha256']['extra'] = 'b' * 64
        with self.assertRaises(ValueError):
            cli.verify_audit(self.dataset, jobs)

    def test_archive_includes_audit_excludes_xyz_and_supports_offline_rebuild(self):
        plan = self.synthetic_plan()
        self.output.mkdir()
        (self.dataset / 'example.xyz').write_bytes(b'world coordinates')
        write_json(self.output / 'plan.json', plan)
        cli.check_snapshots(self.output, plan, restore_missing=True)
        checkpoints = {v['id']: v['checkpoint_sha256'] for v in plan['variants']}
        with patch.dict(cli.CHECKPOINTS, checkpoints), patch.object(cli.report, 'build_report') as build:
            cli.finish(self.output, plan, dataset=self.dataset)
            cli.benchmark.package(self.output)
            with ZipFile(self.root / 'run.zip') as archive:
                self.assertIsNone(archive.testzip())
                self.assertIn('audit/manifest.json', archive.namelist())
                self.assertIn('audit/strength_summary.csv', archive.namelist())
                self.assertIn('measurement_protocol.md', archive.namelist())
                self.assertIn('source/tools/benchmark_aligned_noise.py', archive.namelist())
                self.assertFalse(any(n.endswith('.xyz') for n in archive.namelist()))
            self.dataset.rename(self.root / 'unmounted')
            cli.finish(self.output, plan)
            original = cli.benchmark.sha256_file(self.root / 'run.zip')
            cli.rebuild_archive(self.output)
            self.assertEqual(original, cli.benchmark.sha256_file(self.root / 'run.zip'))
            self.assertEqual(len(list(self.root.glob('run_report_*.zip'))), 1)
            self.assertEqual(build.call_count, 2)
            (self.output / 'audit/strength_summary.csv').write_bytes(b'changed')
            with self.assertRaises(ValueError):
                cli.finish(self.output, plan)
            self.assertEqual(build.call_count, 2)
            (self.output / 'measurement_protocol.md').write_bytes(b'changed')
            with self.assertRaises(ValueError):
                cli.check_snapshots(self.output, plan, restore_missing=True)


if __name__ == '__main__':
    unittest.main()
