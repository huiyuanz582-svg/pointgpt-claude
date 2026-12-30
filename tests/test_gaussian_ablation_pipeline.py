"""Simulate the coordinator, a failure, and resumption without torch, CUDA or real data."""

from contextlib import redirect_stdout
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import benchmark_gaussian_ablation as cli
from utils import gaussian_ablation as grid
from utils.denoise_benchmark_report import read_csv, summarize, write_csv, write_json


class PipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        self.root = Path(tmp.name).resolve() / 'evaluation'
        self.archive = self.root.with_suffix('.zip')
        self.names = [f'cloud{i:02d}' for i in range(20)]
        self.scenes = [dict(condition=grid.condition(n, s), points=n, noise=s,
                            noisy_dir=str(self.root.parent / grid.condition(n, s)),
                            clean_root='clean', mesh_root='meshes', dataset=grid.FAMILY,
                            expected_clouds=20, expected_names=self.names,
                            input_files_sha256={str(i): 'a' * 64 for i in range(60)},
                            **grid.FLAGS) for n, s in grid.GRID]
        config = dict(model=dict(NAME='PointTransformer'), dataset={'_base_': dict(DATASET='PUNet')},
                      sor_enable=False, surface_projection=dict(enable=False),
                      distillation=cli.benchmark.SCHEDULE)
        variants = []
        for role in grid.MODELS:
            teacher = role.startswith('teacher')
            path = self.root.parent / (('teacher' if teacher else role) + '.pth')
            path.write_bytes(path.name.encode())
            variants.append(dict(id=role, kind='teacher' if teacher else 'student',
                                 steps=10 if role == 'teacher_10' else 4, checkpoint=str(path),
                                 checkpoint_sha256=cli.benchmark.sha256_file(path),
                                 expected_epoch=grid.EXPECTED_EPOCHS[role]))
        for mocker in (patch.dict(os.environ),
                       patch.dict(grid.HASHES, {v['id']: v['checkpoint_sha256'] for v in variants}),
                       patch.object(grid, 'discover_scenes', return_value=self.scenes),
                       patch.object(cli.suite, 'load_config', return_value=(config, None)),
                       patch.object(cli, 'build_variants', return_value=variants),
                       patch.object(cli.benchmark, 'check_saved_checkpoints'),
                       patch.object(cli.suite.subprocess, 'Popen', side_effect=self.mock_worker)):
            mocker.start()
            self.addCleanup(mocker.stop)
        self.started = []
        self.interrupt = 1

    def invoke(self, *options):
        args = ['ablation', '--output_root', str(self.root), *options]
        with patch.object(sys, 'argv', args), redirect_stdout(io.StringIO()) as stream:
            cli.main()
            return stream.getvalue()

    def mock_worker(self, command, **kwargs):
        index = int(command[-1])
        self.started.append(index)
        plan = cli.benchmark.load_json(command[-3])
        job = plan['jobs'][index]
        variant = job['variant']
        path = self.root / variant['id'] / job['condition']
        code = int(index == self.interrupt)
        if code:
            (path / 'test_metrics.csv').write_bytes(b'partial')
        else:
            rows = [dict(name=name, sigma0=job['noise'], input_points=job['points'],
                         output_points=job['points'], cd_x1e4=index + i, p2m_x1e4=i / 2)
                    for i, name in enumerate(job['expected_names'])]
            write_csv(path / 'test_metrics.csv', rows)
            (path / 'timing_runs.csv').write_bytes(b'name,repeat,latency_ms\n')
            manifest = dict(job=job, settings=plan['settings'], checkpoint_epoch=variant['expected_epoch'],
                            quality_protocol=grid.PROTOCOL, environment={'device': 'synthetic'},
                            input_sha256=dict.fromkeys(self.names, 'a' * 64),
                            mesh_sha256=dict.fromkeys(self.names, 'b' * 64))
            write_json(path / 'manifest.json', manifest)
            stats = summarize([], rows, job['points'], 1, measure_efficiency=False)
            write_json(path / 'summary.json', dict(complete=True, **stats))
        return SimpleNamespace(stdout=['synthetic\n'], wait=lambda: code, poll=lambda: code)

    def fail_during_second_job(self):
        with self.assertRaises(subprocess.CalledProcessError):
            self.invoke('--auto_resume')
        self.assertEqual(self.started, [0, 1])
        self.assertFalse(self.archive.exists())
        return self.root / 'teacher_10' / grid.condition(10000, 0.01)

    def test_resume_recomputes_partial_job_skips_complete_and_packages_all_clouds(self):
        self.fail_during_second_job()
        self.interrupt = None
        self.assertIn('ZIP_VERIFIED=PASS', self.invoke('--auto_resume'))
        self.assertEqual(self.started[2:], list(range(1, 48)))
        with ZipFile(self.archive) as z:
            self.assertIsNone(z.testzip())
            self.assertFalse(any(name.endswith(('.xyz', '.off', '.pth', '.tmp')) for name in z.namelist()))
            self.assertEqual(sum(p.endswith('/test_metrics.csv') for p in z.namelist()), 48)
            self.assertEqual(json.loads(z.read('summary.json'))['counts'],
                             dict(scenes=8, models=6, jobs=48, quality_rows=960))
            def csv_rows(name):
                return list(csv.DictReader(io.StringIO(z.read(name).decode())))
            comparison = csv_rows('comparison.csv')
            self.assertEqual([r['method'] for r in comparison], ['T10', 'T4', 'A0', 'A4', 'B2', 'B3'])
            self.assertEqual(float(comparison[0]['10K_2.5pct_cd_x1e4']), 12 + 9.5)
            self.assertEqual(float(comparison[-1]['mean_cd_x1e4']), 5 + 21 + 9.5)
            rows = csv_rows('summary.csv')
            self.assertEqual(len(rows), 48)
            self.assertNotIn('latency_mean_ms', rows[0])
            self.assertTrue(all(float(r['p2m_min_triangle_area']) == 0.0 for r in rows))
            clouds = csv_rows('per_cloud.csv')
            self.assertEqual(len(clouds), 960)
            self.assertEqual(len({(r['condition'], r['method'], r['name']) for r in clouds}), 960)
            self.assertTrue(all(r['noise'] == r['sigma0'] for r in clouds))
        with self.assertRaises(FileExistsError):
            self.invoke('--resume')
        with patch.object(cli, 'make_plan', side_effect=AssertionError('Must not restart')):
            self.assertIn('ZIP_VERIFIED=PASS', self.invoke('--auto_resume'))
        self.invoke('--report_only', str(self.root))
        self.assertEqual(len(self.started), 49)

    def test_existing_zip_missing_a_table_is_not_treated_as_complete(self):
        self.fail_during_second_job()
        plan = cli.benchmark.load_json(self.root / 'plan.json')
        with ZipFile(self.archive, 'w') as z:
            z.writestr('plan.json', json.dumps(plan))
            z.writestr('summary.json', json.dumps(dict(complete=True, counts=grid.COUNTS,
                                                       settings=plan['settings'], benchmark_mode=grid.MODE)))
            z.writestr('comparison.csv', 'method\nT10\n')
        with self.assertRaisesRegex(ValueError, 'Incomplete ZIP table'):
            self.invoke('--auto_resume')
        self.assertEqual(self.started, [0, 1])

    def test_resume_rejects_changed_inputs(self):
        self.fail_during_second_job()
        self.scenes[0]['input_files_sha256']['0'] = 'b' * 64
        with self.assertRaisesRegex(ValueError, 'Resume requires identical'):
            self.invoke('--resume')
        self.assertEqual(self.started, [0, 1])

    def test_resume_rejects_missing_cloud(self):
        path = self.fail_during_second_job() / 'test_metrics.csv'
        write_csv(path, read_csv(path)[:-1])
        with self.assertRaisesRegex(ValueError, 'unique clouds'):
            self.invoke('--resume')
        self.assertFalse(self.archive.exists())

    def test_resume_rejects_wrong_p2m_threshold(self):
        path = self.fail_during_second_job() / 'manifest.json'
        manifest = cli.benchmark.load_json(path)
        manifest['quality_protocol']['p2m_min_triangle_area'] = 0.005
        write_json(path, manifest)
        with self.assertRaisesRegex(ValueError, 'protocol mismatch'):
            self.invoke('--resume')
        self.assertEqual(self.started, [0, 1])

    def test_plan_only_is_read_only_and_requires_all_eight_scenes(self):
        self.invoke('--plan_only')
        self.assertFalse(self.root.exists())
        self.scenes.pop()
        with self.assertRaisesRegex(ValueError, '48 model/scene'):
            self.invoke('--plan_only')
        self.assertFalse(self.started)

    def test_reject_output_inside_data(self):
        with self.assertRaisesRegex(ValueError, 'outside the test data'):
            self.invoke('--auto_resume', '--data_root', str(self.root.parent))
        self.assertFalse(self.root.exists())


if __name__ == '__main__':
    unittest.main()
