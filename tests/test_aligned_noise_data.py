"""CPU-only synthetic checks for the new noise definitions and the on-disk audit."""

import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from utils import aligned_noise_data as data
from utils import noise_calibration
from utils.denoise_benchmark_report import read_csv


class SamplingTests(unittest.TestCase):
    def test_distributions_in_clean_normalized_frame(self):
        n, s = 50000, .025
        clean = np.linspace(-1, 1, n * 3, dtype=np.float32).reshape(n, 3) * 7 + 2
        center, radius = data._frame(clean)
        for family in ('punet_cov', 'punet_discrete', 'punet_uniform_ball'):
            with self.subTest(family=family):
                seed = data._subseed(f'{family}__50000_poisson_0.025', 'shape')
                eps = data.sample_noise(family, n, s, seed)
                np.testing.assert_array_equal(eps, data.sample_noise(family, n, s, seed))
                noisy = (clean + radius * eps).astype(np.float32)
                stats = data._measure(clean, noisy, center, radius, family, s, eps)
                self.assertTrue(stats['passed'], stats['flags'])
                self.assertAlmostEqual(stats['sigma_ratio'], 1., delta=.025)
                if family == 'punet_cov':
                    self.assertAlmostEqual(stats['std_x'] / stats['std_y'], 1 / .3, delta=.12)
                    self.assertAlmostEqual(stats['std_z'] / stats['std_y'], 1., delta=.05)
                elif family == 'punet_discrete':
                    self.assertAlmostEqual(stats['zero_fraction'], .4, delta=.02)
                    self.assertAlmostEqual(stats['axial_fraction'], .6, delta=.02)
                else:
                    self.assertLessEqual(stats['distance_max'], (math.sqrt(5) + .001) * s)
                    self.assertAlmostEqual(np.mean(np.linalg.norm(eps, axis=1) ** 3) /
                                           (math.sqrt(5) * s) ** 3, .5, delta=.015)

    def test_seeds_distinguish_all_conditions_and_names(self):
        seeds = {data._subseed(f'{family}__{points}_poisson_{s:g}', name)
                 for family, points, s in data.ABD_SCENES for name in ('a', 'b')}
        self.assertEqual(len(seeds), 48)

    def test_all_families_round_trip_fp32_and_replay_without_rescaling(self):
        # Exercise the actual sampler, writer and scene discovery on a small synthetic subset.
        grid = tuple(scene for scene in data.ABD_SCENES if scene[1:] == (50000, .025))
        with tempfile.TemporaryDirectory() as tmp, patch.object(data, 'ABD_SCENES', grid), \
                patch.object(data, 'CLOUDS', 2), patch.object(noise_calibration, 'CLOUDS', 2):
            root = Path(tmp)
            punet, dataset = root / 'PUNet', root / 'generated'
            clean, mesh = punet / 'pointclouds/test/50000_poisson', punet / 'meshes/test'
            clean.mkdir(parents=True)
            mesh.mkdir(parents=True)
            rng = np.random.Generator(np.random.PCG64(0))
            for name, scale in (('a', .5), ('b', 7.)):
                np.savetxt(clean / f'{name}.xyz', rng.normal(size=(50000, 3)) * scale + 1, fmt='%.9g')
                (mesh / f'{name}.off').write_text('OFF\n3 1 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n', encoding='ascii')
            audit = data.prepare_dataset(punet, dataset)
            self.assertEqual(data.prepare_dataset(punet, dataset, reuse=True), audit)
            scenes, ignored = noise_calibration.discover_scenes(
                root, other_noise_root=dataset / 'noisy', grid=grid)
            self.assertFalse(ignored)
            self.assertEqual([s['dataset'] for s in scenes], [s[0] for s in grid])
            self.assertEqual({k: v for s in scenes for k, v in s['input_files_sha256'].items()},
                             audit['input_files_sha256'])
            rows = read_csv(dataset / 'strength_per_cloud.csv')
            self.assertEqual(len(rows), 6)
            self.assertTrue(all(.95 <= float(r['sigma_ratio']) <= 1.05 for r in rows))
            self.assertTrue(all(float(r['sigma_ratio']) != 1. for r in rows))

    def test_scene_mean_can_fail_even_if_individual_clouds_pass(self):
        rows = [dict(sigma_ratio=1.02, sigma_eff=.0102, passed=True)] * 20
        self.assertEqual(data._summarize({}, rows)['flags'], 'scene_sigma_relative')

    def test_correct_rms_alone_does_not_prove_uniform_volume(self):
        clean = np.vstack((np.eye(3), -np.eye(3))).astype(np.float32)
        eps = clean * (.03 * math.sqrt(3))
        stats = data._measure(clean, clean + eps, *data._frame(clean), 'punet_uniform_ball', .03, eps)
        self.assertAlmostEqual(stats['sigma_ratio'], 1., places=5)
        self.assertIn('probability_error', stats['flags'])


class DiskAuditTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.punet = self.root / 'PUNet'
        self.dataset = self.root / 'aligned_dataset'
        self.xyz = self.punet / 'pointclouds/test/10000_poisson/shape.xyz'
        self.mesh = self.punet / 'meshes/test/shape.off'
        self.xyz.parent.mkdir(parents=True)
        self.mesh.parent.mkdir(parents=True)
        clean = np.tile(np.arange(30).reshape(10, 3), (1000, 1))
        np.savetxt(self.xyz, clean, fmt='%d')
        self.mesh.write_text('OFF\n3 1 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n', encoding='ascii')
        grid = (('punet_discrete', 10000, .025),)
        # Exact frequencies let the disk test check the scene gate without relying on one draw.
        choices = np.vstack((np.eye(3), -np.eye(3), np.zeros((4, 3))))
        eps = np.tile(choices, (1000, 1)) * (.025 * math.sqrt(5))
        for p in (patch.object(data, 'CLOUDS', 1), patch.object(data, 'ABD_SCENES', grid),
                  patch.object(noise_calibration, 'CLOUDS', 1), patch.object(data, 'sample_noise', return_value=eps)):
            p.start()
            self.addCleanup(p.stop)

    def test_discoverable_immutable_dataset_and_order_check(self):
        before = self.xyz.read_bytes(), self.mesh.read_bytes()
        audit = data.prepare_dataset(self.punet, self.dataset)
        self.assertIs(audit['passed'], True)
        scenes, ignored = noise_calibration.discover_scenes(
            self.root, other_noise_root=self.dataset / 'noisy', grid=data.ABD_SCENES)
        self.assertFalse(ignored)
        self.assertEqual(audit['input_files_sha256'], scenes[0]['input_files_sha256'])
        row = read_csv(self.dataset / 'strength_summary.csv')[0]
        self.assertEqual(row['condition'], scenes[0]['condition'])
        self.assertEqual(row['noise'], '0.025')
        self.assertAlmostEqual(float(row['sigma_ratio_mean']), 1., places=5)
        with self.assertRaises(FileExistsError):
            data.prepare_dataset(self.punet, self.dataset)
        self.assertEqual(data.prepare_dataset(self.punet, self.dataset, reuse=True), audit)
        path = Path(scenes[0]['noisy_dir']) / self.xyz.name
        path.write_bytes(b''.join(reversed(path.read_bytes().splitlines(keepends=True))))
        with self.assertRaisesRegex(ValueError, 'order'):
            data.prepare_dataset(self.punet, self.dataset, reuse=True)
        self.assertEqual((self.xyz.read_bytes(), self.mesh.read_bytes()), before)

    def test_reuse_checks_raw_hashes_even_for_identical_coordinates(self):
        data.prepare_dataset(self.punet, self.dataset)
        self.xyz.write_bytes(self.xyz.read_bytes() + b'\n')
        with self.assertRaisesRegex(ValueError, 'hashes'):
            data.prepare_dataset(self.punet, self.dataset, reuse=True)

    def test_original_tree_is_protected_and_malformed_data_rejected(self):
        with self.assertRaisesRegex(ValueError, 'isolated'):
            data.prepare_dataset(self.punet, self.xyz.parent / 'nested')
        for invalid in ('1 nan 3\n' * 10000, '1 2\n', '0 0 0\n' * 10000):
            self.xyz.write_text(invalid, encoding='ascii')
            with self.assertRaises(ValueError):
                data.prepare_dataset(self.punet, self.root / f'invalid_{len(invalid)}')

    def test_empty_mesh_and_extra_loader_member_stop_before_generation(self):
        self.mesh.write_bytes(b'')
        with self.assertRaisesRegex(ValueError, 'non-empty'):
            data.prepare_dataset(self.punet, self.dataset)
        # PointCloudDataset accepts this name despite the missing dot.
        self.xyz.with_name('extra_xyz').write_bytes(b'1 2 3\n')
        with self.assertRaisesRegex(ValueError, 'clean .xyz'):
            data.prepare_dataset(self.punet, self.root / 'unmatched')
        data.sample_noise.assert_not_called()

    def test_failure_preserves_evidence_and_is_not_reusable(self):
        with patch.object(data, 'sample_noise', return_value=np.zeros((10000, 3))):
            with self.assertRaisesRegex(ValueError, 'audit failed'):
                data.prepare_dataset(self.punet, self.dataset)
        saved = json.loads((self.dataset / 'manifest.json').read_text(encoding='utf-8'))
        self.assertIs(saved['passed'], False)
        self.assertIn('cloud_sigma_relative', read_csv(self.dataset / 'strength_per_cloud.csv')[0]['flags'])
        with self.assertRaisesRegex(ValueError, 'passed audit'):
            data.prepare_dataset(self.punet, self.dataset, reuse=True)

    def test_interruption_never_certifies_partial_data(self):
        with patch.object(data, 'sample_noise', side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            data.prepare_dataset(self.punet, self.dataset)
        saved = json.loads((self.dataset / 'manifest.json').read_text(encoding='utf-8'))
        self.assertIs(saved['passed'], False)
        self.assertEqual(saved['pair_count'], 0)


if __name__ == '__main__':
    unittest.main()
