"""CPU checks for the paired XYZ noise audit. No model or data download needed."""

import csv
import math
from pathlib import Path
import sys
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT)]
try:
    from audit_noise_strength import audit, load_xyz, measure_cloud, save_report, summarize_scene
finally:
    del sys.path[:2]


class NoiseStrengthAuditTests(unittest.TestCase):
    def setUp(self):
        # Asymmetric interior points distinguish the bounding-box center from the centroid.
        axes = np.vstack((np.eye(3), -np.eye(3)))
        self.clean = np.vstack((axes, [[0.2, 0, 0], [0, 0.4, 0], [0, 0, 0.6], [0, 0, 0]]))
        self.nominal = 0.03
        self.noisy = self.clean.copy()
        self.noisy[:6] += self.nominal * axes

    def test_discrete_noise_and_common_world_transform(self):
        # Six axis directions at 10% each, with the other 40% unchanged.
        for scale, offset in ((1.0, np.zeros(3)), (7.5, np.array([9.0, -2.0, 4.0]))):
            with self.subTest(scale=scale):
                stats = measure_cloud(scale * self.clean + offset, scale * self.noisy + offset,
                                      self.nominal)
                self.assertEqual(stats['status'], 'ok')
                self.assertAlmostEqual(stats['clean_radius'], scale)
                self.assertAlmostEqual(stats['zero_fraction'], 0.4)
                self.assertAlmostEqual(stats['sigma_eff'], self.nominal / math.sqrt(5))
                self.assertAlmostEqual(stats['sigma_ratio'], 1 / math.sqrt(5))
                self.assertAlmostEqual(stats['rms_3d'], self.nominal * math.sqrt(0.6))

    def test_bad_row_order_requires_review(self):
        reordered = self.noisy[[3, 4, 5, 0, 1, 2, 8, 9, 6, 7]]
        stats = measure_cloud(self.clean, reordered, self.nominal)
        self.assertEqual(stats['status'], 'review')

    def test_uniform_translation_is_not_random_noise(self):
        translated = self.clean + [self.nominal, 0.0, 0.0]
        stats = measure_cloud(self.clean, translated, self.nominal)
        self.assertEqual(stats['status'], 'review')
        self.assertAlmostEqual(stats['sigma_eff'], 0.0)
        self.assertAlmostEqual(stats['rms_3d'], self.nominal)

    def test_degenerate_clean_cloud(self):
        with self.assertRaises(ValueError):
            measure_cloud(np.ones_like(self.clean), self.noisy, self.nominal)

    def test_xyz_requires_finite_three_column_rows_and_expected_count(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'sample.xyz'
            path.write_text('1 2 3\n4 5 6\n', encoding='utf-8')
            xyz, digest = load_xyz(path, 2)
            np.testing.assert_array_equal(xyz, [[1, 2, 3], [4, 5, 6]])
            self.assertEqual(len(digest), 64)
            for data in ('1 2\n3 4\n', '1 2 3 4\n5 6 7 8\n', '1 2 3\n',
                         '1 2 3\n4 nan 6\n', '1 2 inf\n4 5 6\n'):
                with self.subTest(data=data):
                    path.write_text(data, encoding='utf-8')
                    with self.assertRaises(ValueError):
                        load_xyz(path, 2)

    def test_anisotropic_noise_and_review_policy(self):
        noisy = self.clean.copy()
        noisy[:2, 0] += np.array([self.nominal, -self.nominal])
        stats = measure_cloud(self.clean, noisy, self.nominal)
        self.assertAlmostEqual(stats['sigma_ratio'], math.sqrt(0.2 / 3))
        self.assertAlmostEqual(stats['principal_std_max'], self.nominal * math.sqrt(0.2))
        self.assertAlmostEqual(stats['principal_std_min'], 0)
        bad = measure_cloud(self.clean, self.clean, self.nominal)
        summary = summarize_scene({'dataset': 'punet_cov'}, [stats, bad])
        self.assertEqual(summary['review_clouds'], 1)
        self.assertIsNone(summary['reference_ratio'])
        self.assertIsNone(summary['sigma_eff'])

    def test_one_scene_exports_only_reports_and_keeps_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder, xyz in [('clean', self.clean), ('noisy', self.noisy)]:
                (root / folder).mkdir()
                np.savetxt(root / folder / 'shape.xyz', xyz)
            scenes = [dict(dataset='punet_discrete', points=len(self.clean), noise=self.nominal,
                           files=['shape.xyz'], clean_dir=str(root / 'clean'), noisy_dir=str(root / 'noisy'))]
            summary, per_cloud = audit(scenes)
            self.assertEqual(summary[0]['status'], 'ok')
            self.assertAlmostEqual(summary[0]['sigma_ratio'], summary[0]['reference_ratio'])
            output = root / 'report'
            save_report(output, scenes, [], summary, per_cloud)
            with (output / 'summary.csv').open(encoding='utf-8', newline='') as handle:
                self.assertAlmostEqual(float(next(csv.DictReader(handle))['sigma_ratio']), 1 / math.sqrt(5))
            with ZipFile(root / 'report.zip') as archive:
                self.assertEqual(set(archive.namelist()), {'manifest.json', 'per_cloud.csv', 'summary.csv'})
            with self.assertRaises(FileExistsError):
                save_report(output, scenes, [], summary, per_cloud)
            np.testing.assert_array_equal(np.loadtxt(root / 'noisy/shape.xyz'), self.noisy)


if __name__ == '__main__':
    unittest.main()
