"""手工执行的CPU fixture；本次不运行，不加载模型/checkpoint/CUDA。"""

import ast
import copy
import csv
from pathlib import Path
import math
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from utils.denoise_benchmark_report import read_csv, summarize, write_csv, write_json
from utils.student4_full_benchmark import (
    FAMILIES, MODE, OTHER_FAMILIES, build_report, discover_scenes, file_sha256,
    validate_plan, validate_predictions)
from utils.teacher4_generalization import scene_job


def fixture(root, extra_noise=0.025):
    for name, clouds in [('PUNet', ('a', 'b')), ('PCNet', ('c',))]:
        source = root / 'ScoreDenoise/PUNet' if name == 'PUNet' else root / 'PCNet'
        for points in (10000, 50000):
            clean = source / f'pointclouds/test/{points}_poisson'
            clean.mkdir(parents=True)
            for cloud in clouds:
                (clean / f'{cloud}.xyz').write_text('0 0 0\n', encoding='utf-8')
        mesh = source / 'meshes/test'
        mesh.mkdir(parents=True)
        for cloud in clouds:
            (mesh / f'{cloud}.off').write_text('fixture mesh\n', encoding='utf-8')
    for points in (10000, 50000):
        for noise in (0.01, 0.02, extra_noise, 0.03):
            leaf = f'PUNet_{points}_poisson_{noise:g}'
            paths = [root / 'ScoreDenoise/examples/pointclouds/test' / leaf,
                     root / 'other-noise' / f'{leaf}_cov',
                     root / 'other-noise/discrete/generated/nested' / leaf,
                     root / 'other-noise/uniform_ball/generated/nested' / leaf,
                     root / 'other-noise' / f'{leaf}_lap']
            for path in paths:
                path.mkdir(parents=True)
                for cloud in ('a', 'b'):
                    (path / f'{cloud}.xyz').write_text('0 0 0\n', encoding='utf-8')
        for noise in (0.01, 0.02, 0.03):
            path = root / 'PCNet/noisy' / f'PCNet_{points}_poisson_{noise:g}'
            path.mkdir(parents=True)
            (path / 'c.xyz').write_text('0 0 0\n', encoding='utf-8')


def fixture_plan(data_root):
    scenes, _ = discover_scenes(data_root)
    variants = [dict(id=name, kind=kind, steps=4) for name, kind in (
        ('teacher_4', 'teacher'), ('student_baseline', 'student'), ('student_local_endpoint', 'student'))]
    config = dict(model={}, sor_enable=False, surface_projection=dict(enable=False), dataset={'_base_': {}})
    return dict(schema_version=4, benchmark_mode=MODE,
                settings=dict(repeats=3, p2m_min_triangle_area=0.0, sor_enabled=False,
                              surface_projection_enabled=False), variants=variants,
                jobs=[scene_job(scene, variant, config) for scene in scenes for variant in variants])


def write_results(root, plan):
    fields = ['name', 'repeat', 'input_points', 'output_points', 'latency_ms',
              'allocated_before_bytes', 'peak_allocated_bytes', 'peak_reserved_bytes']
    for job in plan['jobs']:
        output = root / job['variant']['id'] / job['condition']
        output.mkdir(parents=True)
        quality = [dict(name=n, sigma0=job['noise'], input_points=job['points'],
                        output_points=job['points'], cd_x1e4=2.0, p2m_x1e4=0.5)
                   for n in job['expected_names']]
        timing = [dict(name=n, repeat=i, input_points=job['points'], output_points=job['points'],
                       latency_ms=(1000, 2000, 3000)[i], allocated_before_bytes=100,
                       peak_allocated_bytes=200, peak_reserved_bytes=300)
                  for n in job['expected_names'] for i in range(3) if job['measure_efficiency']]
        write_csv(output / 'test_metrics.csv', quality)
        with (output / 'timing_runs.csv').open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(timing)
        stats = summarize(timing, quality, job['points'], 3, expected_clouds=job['expected_clouds'],
                          measure_efficiency=job['measure_efficiency'])
        write_json(output / 'summary.json', dict(complete=True, **stats))
        manifest = dict(job=job, settings=plan['settings'], checkpoint_epoch=1, parameters=100,
                        environment=dict(gpu_name='fixture'),
                        input_sha256={n: 'input hash' for n in job['expected_names']},
                        mesh_sha256={n: 'mesh hash' for n in job['expected_names']},
                        quality_protocol=dict(p2m_min_triangle_area=0.0, sor_enabled=False,
                                              surface_projection_enabled=False))
        if job['save_xyz']:
            records = {}
            for name in job['expected_names']:
                path = output / 'predictions' / f'{name}.xyz'
                path.parent.mkdir(exist_ok=True)
                path.write_text('0.0 0.0 0.0\n' * job['points'], encoding='utf-8')
                records[name] = dict(path=f'predictions/{name}.xyz', bytes=path.stat().st_size,
                                     sha256=file_sha256(path), points=job['points'],
                                     coordinate_space='world', sor_enabled=False, quality_repeat=0)
            manifest['prediction_files'] = records
        write_json(output / 'manifest.json', manifest)


class DiscoveryTests(unittest.TestCase):
    def test_recursive_three_noises_exclude_lap_and_keep_exact_38_scenes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            scenes, ignored = discover_scenes(root)
            self.assertEqual(len(scenes), 38)
            self.assertEqual([sum(s['dataset'] == f for s in scenes) for f in FAMILIES], [8, 8, 8, 8, 6])
            self.assertEqual(sum(s['measure_efficiency'] for s in scenes), 6)
            self.assertEqual(sum(s['save_xyz'] for s in scenes), 2)
            self.assertEqual(sum(s['reason'] == 'excluded_laplacian' for s in ignored), 8)
            self.assertTrue(all(not s['evaluate_sor_both'] and not s['measure_sor_efficiency'] for s in scenes))

    def test_fourth_noise_level_is_discovered_without_assuming_2_5_percent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root, extra_noise=0.015)
            scenes, _ = discover_scenes(root)
            self.assertEqual(sum(s['noise'] == 0.015 for s in scenes), 8)

    def test_missing_scene_missing_pair_duplicate_and_mesh_are_rejected(self):
        for failure in ('scene', 'pair', 'duplicate', 'mesh'):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                fixture(root)
                leaf = root / 'other-noise/discrete/generated/nested/PUNet_10000_poisson_0.02'
                if failure == 'scene':
                    for path in leaf.glob('*.xyz'):
                        path.unlink()
                    expected = 'expected 8'
                elif failure == 'pair':
                    (leaf / 'a.xyz').unlink()
                    expected = 'Incomplete clean/noisy pairing'
                elif failure == 'duplicate':
                    duplicate = root / 'other-noise/discrete/duplicate/PUNet_10000_poisson_0.02'
                    duplicate.mkdir(parents=True)
                    for n in ('a', 'b'):
                        (duplicate / f'{n}.xyz').write_text('0 0 0\n', encoding='utf-8')
                    expected = 'Duplicate scene'
                else:
                    (root / 'PCNet/meshes/test/c.off').unlink()
                    expected = 'Missing P2M mesh'
                with self.assertRaisesRegex((ValueError, FileNotFoundError), expected):
                    discover_scenes(root)


class ReportTests(unittest.TestCase):
    def test_114_quality_18_efficiency_and_only_two_gaussian_xyz_scenes_per_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            plan = fixture_plan(root)
            result = root / 'result'
            write_results(result, plan)
            rows = build_report(result, plan)
            self.assertEqual(len(rows), 114)
            self.assertEqual(len(read_csv(result / 'comparison.csv')), 38)
            efficiency = read_csv(result / 'efficiency.csv')
            self.assertEqual(len(efficiency), 18)
            self.assertEqual({r['dataset'] for r in efficiency}, set(OTHER_FAMILIES))
            self.assertTrue(all(r['sor_enabled'] == 'False' and r['p2m_min_triangle_area'] == '0.0'
                                and r['steps'] == '4' for r in efficiency))
            self.assertEqual(len(read_csv(result / 'predictions.csv')), 9)
            self.assertEqual(len(read_csv(result / 'timing_runs.csv')), 108)
            self.assertEqual(len(read_csv(result / 'per_cloud.csv')), 210)
            for row in rows:
                if not row['measure_efficiency']:
                    self.assertIsNone(row['latency_mean_seconds'])

    def test_export_changes_missing_models_sor_and_metric_drift_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            plan = fixture_plan(root)
            changed = copy.deepcopy(plan)
            changed['jobs'].pop()
            with self.assertRaisesRegex(ValueError, 'identical data'):
                validate_plan(changed)
            changed = copy.deepcopy(plan)
            changed['jobs'][0]['config']['sor_enable'] = True
            with self.assertRaisesRegex(ValueError, 'SOR'):
                validate_plan(changed)
            changed = copy.deepcopy(plan)
            changed['settings']['p2m_min_triangle_area'] = 0.005
            with self.assertRaisesRegex(ValueError, 'min_triangle_area'):
                validate_plan(changed)
            result = root / 'result'
            write_results(result, plan)
            job = next(j for j in plan['jobs'] if j['save_xyz'])
            output = result / job['variant']['id'] / job['condition']
            import json
            manifest = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
            record = next(iter(manifest['prediction_files'].values()))
            (output / record['path']).write_text('changed\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'changed exported XYZ'):
                validate_predictions(output, job, manifest)


class P2MThresholdTests(unittest.TestCase):
    def test_zero_is_explicitly_forwarded_and_legacy_default_is_preserved(self):
        # 只编译度量包装函数，避免导入torch/trimesh/pytorch3d及CUDA扩展。
        source = Path(__file__).resolve().parents[1] / 'utils/p2m_loss.py'
        tree = ast.parse(source.read_text(encoding='utf-8-sig'))
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == 'point_mesh_bidir_distance_single_unit_sphere')
        tensor = SimpleNamespace(dim=lambda: 2, unsqueeze=lambda axis: 'batched')
        loss = mock.Mock(return_value=1.0)
        fake = SimpleNamespace(structures=SimpleNamespace(Pointclouds=lambda x: x, Meshes=lambda x, y: (x, y)),
                               loss=SimpleNamespace(point_mesh_face_distance=loss))
        namespace = dict(math=math, pytorch3d=fake, normalize_sphere=lambda x: ([tensor], None, None),
                         normalize_pcl=lambda x, **kw: [tensor])
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'), namespace)
        fn = namespace[node.name]
        fn(tensor, tensor, tensor, min_triangle_area=0.0)
        self.assertEqual(loss.call_args.kwargs, {'min_triangle_area': 0.0})
        loss.reset_mock()
        fn(tensor, tensor, tensor)
        self.assertEqual(loss.call_args.kwargs, {})
        with self.assertRaisesRegex(ValueError, 'nonnegative'):
            fn(tensor, tensor, tensor, min_triangle_area=-1.0)


if __name__ == '__main__':
    unittest.main()
