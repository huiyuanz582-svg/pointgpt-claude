"""CPU-only discovery checks with temporary PUNet filenames and synthetic data."""

from pathlib import Path
import tempfile
import unittest

from utils.gaussian_ablation import discover_scenes
from utils.teacher4_generalization import verify_inputs


GRID = tuple((n, s) for n in (10000, 50000) for s in (0.01, 0.02, 0.025, 0.03))


class GaussianSceneTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)
        self.source = self.data / 'ScoreDenoise/PUNet'
        self.noisy = self.data / 'ScoreDenoise/examples/pointclouds/test'
        self.names = [f'shape{i:02d}' for i in range(20)]
        self.mesh = self.source / 'meshes/test'
        self.mesh.mkdir(parents=True)
        for name in self.names:
            (self.mesh / f'{name}.off').write_bytes(b'OFF\n')
        for n in (10000, 50000):
            self.clouds(self.source / f'pointclouds/test/{n}_poisson')
        for n, s in GRID:
            self.clouds(self.noisy / f'PUNet_{n}_poisson_{s:g}')
        self.level_025 = self.noisy / 'PUNet_10000_poisson_0.025'

    def clouds(self, path):
        path.mkdir(parents=True)
        for name in self.names:
            (path / f'{name}.xyz').write_bytes(b'0 0 0\n')

    def test_only_exact_gaussian_grid_without_efficiency_or_exports(self):
        for extra in ('PUNet_10000_poisson_0.01_cov', 'discrete/PUNet_10000_poisson_0.01',
                      'PCNet_50000_poisson_0.03', 'PCNet/10000_poisson_0.01', 'PUNet_10000_poisson_0.015',
                      'PUNet_30000_poisson_0.01'):
            self.clouds(self.noisy / extra)
        scenes = discover_scenes(self.data)
        self.assertCountEqual([(s['points'], s['noise']) for s in scenes], GRID)
        self.assertEqual(len({s['condition'] for s in scenes}), 8)
        for scene in scenes:
            self.assertEqual(scene['dataset'], 'punet_gaussian')
            self.assertEqual(scene['expected_clouds'], 20)
            self.assertCountEqual(scene['expected_names'], self.names)
            self.assertEqual(len(scene['input_files_sha256']), 60)
            for flag in ('measure_efficiency', 'measure_sor_efficiency', 'evaluate_sor_both', 'save_xyz'):
                self.assertIs(scene[flag], False)

    def test_another_level_cannot_replace_two_and_a_half_percent(self):
        self.level_025.rename(self.noisy / 'PUNet_10000_poisson_0.015')
        with self.assertRaises((ValueError, FileNotFoundError)):
            discover_scenes(self.data)

    def test_duplicate_numeric_level(self):
        self.clouds(self.noisy / 'PUNet_10000_poisson_0.0250')
        with self.assertRaises(ValueError):
            discover_scenes(self.data)

    def test_unmatched_cloud(self):
        (self.level_025 / 'shape00.xyz').rename(self.level_025 / 'unexpected.xyz')
        with self.assertRaises((ValueError, FileNotFoundError)):
            discover_scenes(self.data)

    def test_matching_but_incomplete_test_set(self):
        for path in self.data.rglob('shape00.xyz'):
            path.unlink()
        with self.assertRaises((ValueError, FileNotFoundError)):
            discover_scenes(self.data)

    def test_missing_mesh(self):
        (self.mesh / 'shape00.off').unlink()
        with self.assertRaises((ValueError, FileNotFoundError)):
            discover_scenes(self.data)

    def test_changed_file_breaks_input_verification(self):
        scenes = discover_scenes(self.data)
        scene = next(s for s in scenes if (s['points'], s['noise']) == (10000, 0.025))
        verify_inputs(scene)
        (self.level_025 / 'shape00.xyz').write_bytes(b'1 0 0\n')
        with self.assertRaises(ValueError):
            verify_inputs(scene)


if __name__ == '__main__':
    unittest.main()
