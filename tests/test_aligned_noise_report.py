"""Synthetic worker records for the aligned suite. No CUDA, models or dataset required."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from utils import aligned_noise_report as report
from utils.denoise_benchmark_report import read_csv, summarize, write_csv, write_json
from utils.noise_calibration import ABD_SCENES, MODELS, PROTOCOL
from utils.teacher4_generalization import scene_job


def make_plan(root):
    settings = dict(seed=0, warmup=2, repeats=3, quality_repeat=0, vote_times=1, patch_batch=1,
                    cpu_threads=8, device=0, precision='float32, no autocast', teacher_step_size=0.3,
                    teacher_decay=0.95, student_steps=4, student_teacher_nodes=[0, 2, 5, 7, 10],
                    student_eta=1.0, student_decay=[0.95 ** n for n in (2, 3, 2, 3)], **PROTOCOL)
    variants = []
    for model, (kind, steps) in MODELS.items():
        digest = 'a' if kind == 'teacher' else 'b' if model == 'student_baseline' else 'c'
        variants.append(dict(id=model, kind=kind, steps=steps, checkpoint=f'/models/{digest}.pth',
                             checkpoint_sha256=digest * 64))
    config = dict(dataset={'_base_': {}}, model=dict(NAME='PointTransformer'), test_patch_batch=1,
                  sor_enable=False, surface_projection=dict(enable=False))
    names = [f'cloud_{i:02d}' for i in range(20)]
    jobs, audit = [], []
    for dataset, points, noise in ABD_SCENES:
        condition = f'{dataset}__{points}_poisson_{noise:g}'
        identity = dict(dataset=dataset, points=points, noise=noise, condition=condition)
        audit.append(dict(identity, clouds=20, passed=True, failed_clouds=0, flags='',
                          sigma_ratio_min=0.95, sigma_ratio_max=1.05,
                          sigma_eff_mean=noise * 1.002, sigma_ratio_mean=1.002))
        hashes = {}
        for name in names:
            hashes[f'/noisy/{condition}/{name}.xyz'] = 'd' * 64
            hashes[f'/clean/{points}_poisson/{name}.xyz'] = 'e' * 64
            hashes[f'/mesh/test/{name}.off'] = 'f' * 64
        scene = dict(identity, expected_clouds=20, expected_names=names, input_files_sha256=hashes,
                     noisy_dir=f'/noisy/{condition}', clean_root='/clean', mesh_root='/mesh',
                     measure_efficiency=True, evaluate_sor_both=False, measure_sor_efficiency=False,
                     save_xyz=False)
        jobs.extend(scene_job(scene, variant, config) for variant in variants)
    (root / 'audit').mkdir()
    write_csv(root / 'audit' / 'strength_summary.csv', audit)
    return dict(benchmark_mode='aligned_noise', schema_version=1, variants=variants,
                settings=settings, jobs=jobs)


def worker_files(root, job, settings):
    model, points, names = job['variant']['id'], job['points'], job['expected_names']
    output = root / model / job['condition']
    output.mkdir(parents=True)
    config = deepcopy(job['config'])
    config['dataset']['_base_']['TEST_NOISY_DIR'] = f'PUNet_{points}_poisson_{job["noise"]:g}'
    manifest = dict(job=job, settings=settings, config=config, parameters=12345,
                    checkpoint_epoch=report.EPOCHS[model], quality_protocol=dict(mesh_root='/mesh', **PROTOCOL),
                    environment=dict(gpu_name='GPU', torch='2', pytorch3d='0.7', cuda='11',
                                     precision='float32_no_autocast', cpu_threads=8),
                    gpu_memory_limit=dict(device='cuda:0'), input_sha256={n: '1' * 64 for n in names},
                    mesh_sha256={n: 'f' * 64 for n in names})
    write_json(output / 'manifest.json', manifest)
    quality = [dict(name=n, input_points=points, output_points=points, sigma0=job['noise'],
                    cd_x1e4=1.25, p2m_x1e4=0.5) for n in names]
    scale = 2 if model == 'teacher_10' else 1
    timings = [dict(name=n, input_points=points, output_points=points, repeat=r,
                    latency_ms=(9 + r) * scale, allocated_before_bytes=1024,
                    peak_allocated_bytes=2 ** 30, peak_reserved_bytes=2 ** 31)
               for r in range(3) for n in names]
    write_csv(output / 'test_metrics.csv', quality)
    write_csv(output / 'timing_runs.csv', timings)
    write_json(output / 'summary.json', dict(complete=True, **summarize(timings, quality, points, 3)))
    return output


class AlignedReportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plan = make_plan(self.root)

    def test_complete_offline_report_and_speedup(self):
        self.plan['jobs'].reverse()  # Teacher10 need not be encountered first.
        for job in self.plan['jobs']:
            worker_files(self.root, job, self.plan['settings'])
        rows = report.build_report(self.root, self.plan)
        self.assertEqual(len(rows), 96)
        self.assertEqual(len(read_csv(self.root / 'summary.csv')), 96)
        self.assertEqual(len(read_csv(self.root / 'per_cloud.csv')), 1920)
        self.assertEqual(len(read_csv(self.root / 'timing_runs.csv')), 5760)
        comparison = read_csv(self.root / 'comparison.csv')
        self.assertEqual(len(comparison), 24)
        self.assertEqual(float(comparison[0]['student_local_endpoint_speedup_vs_teacher10']), 2)
        row = next(r for r in rows if r['variant'] == 'teacher_4' and r['noise'] == 0.025)
        self.assertEqual(row['sigma0'], 0.025)
        self.assertAlmostEqual(row['sigma_eff_mean'], 0.025 * 1.002)
        self.assertAlmostEqual(row['latency_mean_seconds'], 0.01)
        self.assertAlmostEqual(row['latency_std_seconds'], (2 / 3) ** 0.5 / 1000)
        self.assertEqual(row['clouds_per_second'], 100)
        self.assertEqual((row['peak_allocated_gib'], row['peak_reserved_gib']), (1, 2))
        saved = json.loads((self.root / 'summary.json').read_text(encoding='utf-8'))
        self.assertEqual(saved['model_means']['teacher_10']['speedup_vs_teacher10'], 1)
        self.assertEqual(saved['model_means']['teacher_4']['cd_x1e4'], 1.25)
        self.assertTrue((self.root / 'README.md').is_file())

    def test_reject_old_protocol_missing_scene_or_different_files(self):
        for change in (lambda p: p['jobs'].pop(),
                       lambda p: p['jobs'][0].update(calibration='B'),
                       lambda p: p['jobs'][0].update(measure_efficiency=False),
                       lambda p: p['jobs'][0]['config']['dataset']['_base_'].update(TEST_NOISE=0.03),
                       lambda p: p['jobs'][0]['input_files_sha256'].update({'/mesh/test/cloud_00.off': '3' * 64}),
                       lambda p: p['settings'].update(warmup=1)):
            plan = deepcopy(self.plan)
            change(plan)
            with self.assertRaises(ValueError):
                report.validate_plan(plan)

    def test_reject_failed_strength_before_reading_jobs(self):
        source = self.root / 'audit' / 'strength_summary.csv'
        rows = read_csv(source)
        for change in [dict(passed=False), dict(clouds=19), dict(sigma_ratio_min=0.949),
                       dict(sigma_ratio_max=1.051), dict(sigma_ratio_min='nan'),
                       dict(sigma_ratio_mean=1.011, sigma_eff_mean=1.011 * float(rows[0]['noise'])),
                       dict(sigma_ratio_mean=0.989, sigma_eff_mean=0.989 * float(rows[0]['noise']))]:
            with self.subTest(change=change):
                write_csv(source, [dict(rows[0], **change)] + rows[1:])
                with self.assertRaisesRegex(ValueError, 'strength'):
                    report.build_report(self.root, self.plan)

    def test_reject_mixed_inputs_or_environment_before_publishing(self):
        for job in self.plan['jobs'][:2]:
            output = worker_files(self.root, job, self.plan['settings'])
        path = output / 'manifest.json'
        initial = json.loads(path.read_text(encoding='utf-8'))
        for section, key, value in [('environment', 'gpu_name', 'other'),
                                    ('input_sha256', 'cloud_00', '9' * 64),
                                    ('mesh_sha256', 'cloud_00', '9' * 64)]:
            manifest = deepcopy(initial)
            manifest[section][key] = value
            write_json(path, manifest)
            with self.assertRaises(ValueError):
                report.build_report(self.root, self.plan)
            self.assertFalse((self.root / 'summary.csv').exists())

    def test_resume_rejects_changed_sigma_and_missing_timing(self):
        job, settings = self.plan['jobs'][0], self.plan['settings']
        output = worker_files(self.root, job, settings)
        for filename in ('test_metrics.csv', 'timing_runs.csv'):
            path = output / filename
            rows = read_csv(path)
            if filename == 'test_metrics.csv':
                write_csv(path, [dict(rows[0], sigma0=job['noise'] + 1e-8)] + rows[1:])
            else:
                write_csv(path, rows[:-1])
            with self.assertRaises(ValueError):
                report.validate_result(self.root, job, settings)
            write_csv(path, rows)


if __name__ == '__main__':
    unittest.main()
