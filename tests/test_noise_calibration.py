"""Manual CPU checks for the quality-only noise calibration suite."""

from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from utils import noise_calibration as calibration
from utils.denoise_benchmark_report import read_csv, write_csv, write_json
from utils.noise_calibration import discover_scenes, inference_sigma


FACTORS = {'punet_cov': math.sqrt(1.18 / 3),
           'punet_discrete': 1 / math.sqrt(5),
           'punet_uniform_ball': 1 / math.sqrt(5)}


class SigmaTests(unittest.TestCase):
    def test_only_c_depends_on_the_individual_cloud_radius(self):
        for family, factor in FACTORS.items():
            for radius in (0.85, 1.0, 1.1):
                for nominal in (0.01, 0.03):
                    with self.subTest(family=family, radius=radius, nominal=nominal):
                        self.assertEqual(inference_sigma(family, 'A', nominal, radius), nominal)
                        self.assertAlmostEqual(inference_sigma(family, 'B', nominal, radius),
                                               nominal * factor)
                        self.assertAlmostEqual(inference_sigma(family, 'C', nominal, radius),
                                               nominal * factor / radius)

    def test_invalid_inputs_are_rejected_in_every_group(self):
        for mode in 'ABCDE':
            for bad in (0.0, -0.1, math.inf, -math.inf, math.nan):
                with self.subTest(mode=mode, bad=bad):
                    with self.assertRaises(ValueError):
                        inference_sigma('punet_cov', mode, bad, 1.0)
                    with self.assertRaises(ValueError):
                        inference_sigma('punet_cov', mode, 0.01, bad)
        with self.assertRaises(ValueError):
            inference_sigma('punet_cov', 'F', 0.03, 1.0)
        with self.assertRaises(ValueError):
            inference_sigma('punet_gaussian', 'A', 0.03, 1.0)

    def test_d_clips_only_nominal_sigma(self):
        for family in FACTORS:
            for radius in (0.85, 1.1):
                for nominal, expected in ((0.001, 0.005), (0.005, 0.005), (0.01, 0.01),
                                          (0.02, 0.02), (0.025, 0.02), (0.03, 0.02)):
                    with self.subTest(family=family, radius=radius, nominal=nominal):
                        self.assertEqual(inference_sigma(family, 'D', nominal, radius), expected)

    def test_e_uses_one_unclipped_factor_for_all_families(self):
        for family in FACTORS:
            for radius in (0.85, 1.1):
                for nominal in (0.01, 0.02, 0.025, 0.03):
                    with self.subTest(family=family, radius=radius, nominal=nominal):
                        sigma = inference_sigma(family, 'E', nominal, radius)
                        self.assertAlmostEqual(sigma, nominal / math.sqrt(5), places=14)
                        sigma_b = inference_sigma(family, 'B', nominal, radius)
                        self.assertEqual(sigma == sigma_b, family != 'punet_cov')


def fixture(root, *, fault=None, full_grid=False):
    """Only filenames and bytes are needed for discovery and hashing."""
    punet = root / 'ScoreDenoise/PUNet'
    other = root / 'other-noise'
    names = [f'shape{i:02d}' for i in range(19 if fault == 'count' else 20)]

    def clouds(directory, labels):
        directory.mkdir(parents=True)
        for name in labels:
            (directory / f'{name}.xyz').write_text('0 0 0\n', encoding='utf-8')

    mesh = punet / 'meshes/test'
    mesh.mkdir(parents=True)
    for name in names:
        if fault != 'mesh' or name != names[0]:
            (mesh / f'{name}.off').write_text('OFF\n', encoding='utf-8')
    levels = (0.01, 0.02, 0.025, 0.03) if full_grid else (0.01, 0.03)
    for points in (10000, 50000):
        clouds(punet / f'pointclouds/test/{points}_poisson', names)
        for noise in levels:
            leaf = f'PUNet_{points}_poisson_{noise:g}'
            clouds(other / f'{leaf}_cov', names)
            clouds(other / 'uniform_ball/nested' / leaf, names)
            selected = (points, noise) == (50000, 0.01)
            if selected and fault == 'missing':
                continue
            if selected and fault == 'duplicate':
                clouds(other / 'discrete/duplicate' / leaf, names)
            labels = names[1:] + ['unexpected'] if selected and fault == 'pair' else names
            clouds(other / 'discrete/nested/deeper' / leaf, labels)
    # Unrequested directories must not require a complete test set.
    clouds(other / 'PUNet_10000_poisson_0.01_lap', ['extra'])
    if not full_grid:
        clouds(other / 'PUNet_10000_poisson_0.02_cov', ['extra'])
        clouds(other / 'discrete/PUNet_50000_poisson_0.025', ['extra'])


class DiscoveryTests(unittest.TestCase):
    def test_exact_grid_without_gaussian_or_pcnet(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            scenes, ignored = discover_scenes(root)
            self.assertEqual(len(scenes), 12)
            self.assertEqual({(s['dataset'], s['points'], s['noise']) for s in scenes},
                             {(family, n, s) for family in FACTORS
                              for n in (10000, 50000) for s in (0.01, 0.03)})
            self.assertEqual(len({s['condition'] for s in scenes}), 12)
            self.assertIsInstance(ignored, list)
            for scene in scenes:
                self.assertEqual(scene['expected_clouds'], 20)
                self.assertEqual(len(set(scene['expected_names'])), 20)
                self.assertEqual(len(scene['input_files_sha256']), 60)
                self.assertFalse(scene['measure_efficiency'])
                self.assertFalse(scene['evaluate_sor_both'])

    def test_incomplete_or_ambiguous_grid_is_rejected(self):
        for fault in ('missing', 'duplicate', 'pair', 'mesh', 'count'):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                fixture(root, fault=fault)
                with self.assertRaises((ValueError, FileNotFoundError)):
                    discover_scenes(root)

    def test_abd_does_not_accept_missing_intermediate_levels(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture(Path(tmp))
            with self.assertRaises(ValueError):
                discover_scenes(tmp, grid=calibration.ABD_SCENES)


CPU_ENV = dict(device='cpu', torch='cpu', cuda=None, cudnn=None, pytorch3d='test', precision='fp32',
               matmul_tf32=False, cudnn_tf32=False, cudnn_benchmark=False, cudnn_deterministic=False)


def synthetic_result(root, job, settings):
    mode, nominal = job['calibration'], job['noise']
    rows = []
    for i, name in enumerate(job['expected_names']):
        radius = 0.9 + i / 100
        rows.append(dict(name=name, input_points=job['points'], output_points=job['points'],
                         calibration=mode, nominal_sigma=nominal, clean_radius=radius,
                         sigma0=inference_sigma(job['dataset'], mode, nominal, radius),
                         cd_x1e4={'A': 4, 'B': 3, 'C': 5, 'D': 2, 'E': 1.5}[mode], p2m_x1e4=0))
    hashes = {name: name for name in job['expected_names']}
    manifest = dict(environment=CPU_ENV, input_sha256=hashes, mesh_sha256=hashes)
    return calibration.quality_summary(job, rows), manifest, rows, []


def synthetic_archive(plan, round2=None):
    """Supply raw records only, with a nested round 2 ZIP for round 3."""
    buffer = io.BytesIO()
    with ZipFile(buffer, 'w') as archive:
        archive.writestr('plan.json', json.dumps(plan))
        archive.writestr('summary.json', json.dumps(dict(complete=True, environment=CPU_ENV)))
        if round2 is not None:
            archive.writestr('round2.zip', round2)
        for job in plan['jobs']:
            if job['calibration'] == 'C':
                continue
            prefix = f'{job["variant"]["id"]}/{job["condition"]}/'
            summary, manifest, rows, _ = synthetic_result(None, job, plan['settings'])
            manifest.update(job=job, settings=plan['settings'], quality_protocol=calibration.PROTOCOL)
            archive.writestr(prefix + 'manifest.json', json.dumps(manifest))
            archive.writestr(prefix + 'summary.json', json.dumps(dict(complete=True, **summary)))
            table = io.StringIO()
            writer = csv.DictWriter(table, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            archive.writestr(prefix + 'test_metrics.csv', table.getvalue())
    return buffer.getvalue()


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as tmp:
            fixture(Path(tmp))
            scenes, _ = discover_scenes(tmp)
        variants = []
        for model, (kind, steps) in calibration.MODELS.items():
            checkpoint = 'teacher' if kind == 'teacher' else model
            variants.append(dict(id=model, kind=kind, steps=steps, checkpoint=checkpoint,
                                 checkpoint_sha256=checkpoint))
        config = dict(dataset={'_base_': {}}, sor_enable=False, surface_projection={'enable': False})
        settings = dict(warmup=0, repeats=0, vote_times=1, patch_batch=1,
                        factors=FACTORS, **calibration.PROTOCOL)
        cls.plan = dict(benchmark_mode=calibration.MODE, schema_version=5,
                        variants=variants, settings=settings,
                        jobs=calibration.make_jobs(scenes, variants, config))

    def test_incomplete_duplicate_or_timed_plan_is_rejected(self):
        jobs = self.plan['jobs']
        calibration.validate_plan(self.plan)
        for invalid in ([j for j in jobs if j['calibration'] != 'C'],
                        jobs[:-1] + [jobs[0]],
                        [dict(jobs[0], measure_efficiency=True)] + jobs[1:]):
            with self.assertRaises(ValueError):
                calibration.validate_plan(dict(self.plan, jobs=invalid))

    def test_abd_reuse_and_new_jobs_preserve_nominal_input_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture(Path(tmp), full_grid=True)
            scenes, _ = discover_scenes(tmp, grid=calibration.ABD_SCENES)
        self.assertEqual(len(scenes), 24)
        jobs = calibration.make_jobs(scenes, self.plan['variants'], self.plan['jobs'][0]['config'],
                                     groups=calibration.ABD_GROUPS)
        expected = {0.01: dict(A='round2', B='round2', D='same_as_A'),
                    0.02: dict(A='new', B='new', D='same_as_A'),
                    0.025: dict(A='new', B='new', D='new'),
                    0.03: dict(A='round2', B='round2', D='new')}
        self.assertEqual(len(jobs), 288)
        self.assertEqual(Counter(calibration.origin(job) for job in jobs),
                         {'new': 144, 'round2': 96, 'same_as_A': 48})
        self.assertEqual({(j['variant']['id'], j['dataset'], j['points'], j['noise'], j['calibration'])
                          for j in jobs},
                         {(m, f, p, n, g) for m in calibration.MODELS for f in FACTORS
                          for p in (10000, 50000) for n in expected for g in 'ABD'})
        for job in jobs:
            nominal, group = job['noise'], job['calibration']
            self.assertEqual(calibration.origin(job), expected[nominal][group])
            self.assertFalse(job['measure_efficiency'])
            data = job['config']['dataset']['_base_']
            self.assertEqual(data['TEST_NOISE'], nominal)
            self.assertEqual(data['TEST_NOISY_PATH'], job['noisy_dir'])
            self.assertIn(f'{job["points"]}_poisson_{nominal:g}', Path(job['noisy_dir']).name)
            self.assertTrue(job['condition'].endswith(f'_{nominal:g}__{group}'))

    def test_round4_only_schedules_cov_e_and_preserves_paired_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture(Path(tmp), full_grid=True)
            scenes, _ = discover_scenes(tmp, grid=calibration.ABD_SCENES)
        jobs = calibration.make_jobs(scenes, self.plan['variants'], self.plan['jobs'][0]['config'],
                                     groups=calibration.ABDE_GROUPS)
        mapping = {calibration.job_key(j): j for j in jobs}
        sources = {key: calibration.origin(j, round4=True) for key, j in mapping.items()}
        self.assertEqual(len(jobs), 384)
        self.assertEqual(Counter(sources.values()), dict(new=32, round2=96, round3=144,
                                                        same_as_A=48, same_as_B=64))
        self.assertEqual({key for key, source in sources.items() if source == 'new'},
                         {(('punet_cov', points, noise), model, 'E')
                          for points in (10000, 50000) for noise in (0.01, 0.02, 0.025, 0.03)
                          for model in calibration.MODELS})
        for (scene, model, group), job in mapping.items():
            family, _, nominal = scene
            source = sources[scene, model, group]
            self.assertFalse(job['measure_efficiency'])
            self.assertEqual(job['config']['dataset']['_base_']['TEST_NOISE'], nominal)
            if group == 'E':
                self.assertEqual(source, 'new' if family == 'punet_cov' else 'same_as_B')
            elif group == 'D':
                self.assertEqual(source, 'same_as_A' if nominal <= 0.02 else 'round3')
            else:
                self.assertIn(group, ('A', 'B'))
                self.assertEqual(source, 'round2' if nominal in (0.01, 0.03) else 'round3')
            if source in ('same_as_A', 'same_as_B'):
                measured = 'A' if group == 'D' else 'B'
                original = mapping[scene, model, measured]
                self.assertEqual(job['config'], original['config'])
                self.assertEqual(job['input_files_sha256'], original['input_files_sha256'])
                self.assertEqual(inference_sigma(family, group, nominal, 0.92),
                                 inference_sigma(family, measured, nominal, 0.92))

    def test_sigma_must_match_each_cloud_radius(self):
        job = next(j for j in self.plan['jobs'] if j['calibration'] == 'C')
        _, _, rows, _ = synthetic_result(None, job, self.plan['settings'])
        rows[0]['sigma0'], rows[1]['sigma0'] = rows[1]['sigma0'], rows[0]['sigma0']
        with self.assertRaises(ValueError):
            calibration.quality_summary(job, rows)

    @patch.object(calibration, 'validate_result', new=synthetic_result)
    def test_abd_round_trip_and_reuse_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root, full_grid=True)
            scenes, _ = discover_scenes(root, grid=calibration.ABD_SCENES)
            jobs = calibration.make_jobs(scenes, self.plan['variants'], self.plan['jobs'][0]['config'],
                                         groups=calibration.ABD_GROUPS)
            old = dict(self.plan, settings=dict(self.plan['settings'], source_sha256={}))
            data = synthetic_archive(old)
            plan = dict(old, jobs=jobs, settings=dict(old['settings']))
            with patch.object(calibration, 'ROUND2_SHA256', hashlib.sha256(data).hexdigest()):
                calibration.prepare_abd(plan, data)
                self.assertEqual(len(plan['jobs']), 144)
                self.assertTrue(all(calibration.origin(j) == 'new' for j in plan['jobs']))
                calibration.build_report(root, plan, round2_data=data)
                self.assertEqual((root / 'round2.zip').read_bytes(), data)
                calibration.build_report(root, plan)
                rows = read_csv(root / 'summary.csv')
                self.assertEqual(len(rows), 288)
                self.assertEqual(len(read_csv(root / 'per_cloud.csv')), 5760)
                self.assertEqual(len(read_csv(root / 'model_comparison.csv')), 72)
                comparisons = read_csv(root / 'comparison.csv')
                self.assertEqual(len(comparisons), 96)
                for row in comparisons:
                    alias = float(row['nominal_sigma']) <= 0.02
                    self.assertEqual(row['D_origin'], 'same_as_A' if alias else 'new')
                    self.assertEqual(float(row['B_vs_D_cd_change_pct']), -25 if alias else 50)
                d_rows = [r for r in rows if r['origin'] == 'same_as_A']
                self.assertEqual(Counter(r['source_round'] for r in d_rows), {'2': 24, '3': 24})
                self.assertTrue(all(r['source_calibration'] == 'A' and r['calibration'] == 'D' for r in d_rows))
                with self.assertRaises(ValueError):
                    calibration.read_round2(plan, data + b'changed')
                plan['reused_jobs'][0]['input_files_sha256']['added.xyz'] = 'mismatch'
                with self.assertRaises(ValueError):
                    calibration.read_round2(plan, data)

    @patch.object(calibration, 'validate_result', new=synthetic_result)
    def test_round4_nested_archive_and_cov_report(self):
        old = dict(self.plan, settings=dict(self.plan['settings'], source_sha256={}))
        round2 = synthetic_archive(old)
        config = old['jobs'][0]['config']

        def new_plan(scenes, groups):
            jobs = calibration.make_jobs(scenes, old['variants'], config, groups=groups)
            return dict(old, jobs=jobs, settings=dict(old['settings']))

        with tempfile.TemporaryDirectory() as tmp, patch.object(
                calibration, 'ROUND2_SHA256', hashlib.sha256(round2).hexdigest()):
            root = Path(tmp)
            fixture(root, full_grid=True)
            scenes, _ = discover_scenes(root, grid=calibration.ABD_SCENES)
            abd = new_plan(scenes, calibration.ABD_GROUPS)
            calibration.prepare_abd(abd, round2)
            round3 = synthetic_archive(abd, round2)
            with patch.object(calibration, 'ROUND3_SHA256', hashlib.sha256(round3).hexdigest()):
                cov, _ = discover_scenes(root, grid=calibration.COV_SCENES)
                self.assertEqual(len(cov), 8)
                plan = new_plan(cov + calibration.archived_non_cov_scenes(round3), calibration.ABDE_GROUPS)
                calibration.prepare_abde(plan, round3)
                self.assertEqual(len(plan['jobs']), 32)
                self.assertTrue(all(j['dataset'] == 'punet_cov' and j['calibration'] == 'E'
                                    for j in plan['jobs']))
                calibration.build_report(root, plan, round3_data=round3)
                self.assertEqual((root / 'round3.zip').read_bytes(), round3)
                calibration.build_report(root, plan)  # Offline report uses the archived copy.
                self.assertEqual(len(read_csv(root / 'summary.csv')), 384)
                self.assertEqual(len(read_csv(root / 'per_cloud.csv')), 7680)
                self.assertEqual(len(read_csv(root / 'model_comparison.csv')), 96)
                self.assertEqual(len(read_csv(root / 'cov_e_vs_b.csv')), 32)
                e = read_csv(root / 'e_summary.csv')
                self.assertEqual(Counter(r['source_round'] for r in e), {'2': 32, '3': 32, '4': 32})
                for row in e:
                    self.assertEqual(row['calibration'], 'E')
                    self.assertAlmostEqual(float(row['k']), 1 / math.sqrt(5))
                    self.assertEqual(row['source_calibration'], 'E' if row['dataset'] == 'punet_cov' else 'B')
                for row in read_csv(root / 'comparison.csv'):
                    expected = -50 if row['dataset'] == 'punet_cov' else 0
                    self.assertEqual(float(row['E_vs_B_cd_change_pct']), expected)
                    self.assertEqual(row['E_vs_B_p2m_change_pct'], '')
                with self.assertRaises(ValueError):
                    calibration.read_round3(plan, round3 + b'changed')
                plan['jobs'][0], plan['reused_jobs'][0] = plan['reused_jobs'][0], plan['jobs'][0]
                with self.assertRaises(ValueError):
                    calibration.validate_plan(plan)

    def test_resume_reads_quality_only_and_rejects_changed_metrics(self):
        job = next(j for j in self.plan['jobs'] if j['calibration'] == 'C')
        settings = self.plan['settings']
        summary, manifest, rows, _ = synthetic_result(None, job, settings)
        manifest.update(job=job, settings=settings, quality_protocol=calibration.PROTOCOL)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / job['variant']['id'] / job['condition']
            output.mkdir(parents=True)
            write_json(output / 'manifest.json', manifest)
            write_json(output / 'summary.json', dict(complete=True, **summary))
            write_csv(output / 'test_metrics.csv', rows)
            self.assertEqual(calibration.validate_result(root, job, settings)[0], summary)
            rows[0]['cd_x1e4'] += 1
            write_csv(output / 'test_metrics.csv', rows)
            with self.assertRaises(ValueError):
                calibration.validate_result(root, job, settings)

    @patch.object(calibration, 'validate_result', new=synthetic_result)
    def test_paired_tables_and_signed_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calibration.build_report(root, self.plan)
            self.assertEqual(len(read_csv(root / 'summary.csv')), 144)
            self.assertEqual(len(read_csv(root / 'per_cloud.csv')), 2880)
            self.assertEqual(len(read_csv(root / 'model_comparison.csv')), 36)
            comparisons = read_csv(root / 'comparison.csv')
            self.assertEqual(len(comparisons), 48)
            self.assertAlmostEqual(float(comparisons[0]['B_cd_change_pct']), -25.0)
            self.assertEqual(comparisons[0]['B_p2m_change_pct'], '')


if __name__ == '__main__':
    unittest.main()
