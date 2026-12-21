"""三种四步模型的38场景发现、完整性检查与汇总；不导入模型或CUDA。"""

from pathlib import Path
import re

from utils.denoise_benchmark_report import write_csv, write_json
from utils.teacher4_generalization import (
    EFFICIENCY_CASES, dataset_root, file_sha256, parse_scene, validate_result as read_scene,
    xyz_directories)


FAMILIES = ('punet_gaussian', 'punet_cov', 'punet_discrete', 'punet_uniform_ball', 'pcnet_gaussian')
OTHER_FAMILIES = FAMILIES[1:4]
SCENE_COUNTS = dict(zip(FAMILIES, (8, 8, 8, 8, 6)))
MODE = 'student4_full_evaluation'
GAUSSIAN_NAME = re.compile(
    r'^(?:(punet|pcnet)[_-])?\d{4,6}_(?:poisson_)?0\.\d+(?:_(?:gaussian|gauss|normal))?$', re.I)


def gaussian_scene(directory, root, family):
    expected = family.split('_')[0]
    for part in directory.relative_to(root).parts:
        match = GAUSSIAN_NAME.fullmatch(part.lower())
        if match and match.group(1) in (None, expected):
            return True
    return False


def other_family(directory, root):
    parts = [part.lower().replace('-', '_') for part in directory.relative_to(root).parts]
    if any(re.search(r'(?:^|_)(?:lap|laplace|laplacian)(?:_|$)', part) for part in parts):
        return None, 'excluded_laplacian'
    found = {family for family, tag in zip(OTHER_FAMILIES, ('cov', 'discrete', 'uniform_ball'))
             if any(re.search(r'(?:^|_)' + tag + r'(?:_|$)', part) for part in parts)}
    if len(found) > 1:
        raise ValueError(f'Ambiguous other-noise labels: {directory}: {sorted(found)}')
    return (found.pop(), None) if found else (None, 'unrecognized_other_noise')


def gaussian_root(data_root, override):
    if override is not None:
        root = Path(override).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f'Missing PUNet Gaussian noisy root: {root}')
        return root
    candidates = [data_root / 'ScoreDenoise/examples/pointclouds/test',
                  data_root / 'examples/pointclouds/test', data_root / 'PUNet/noisy',
                  data_root / 'ScoreDenoise/PUNet/noisy']
    roots = {p.resolve() for p in candidates if p.is_dir()}
    if len(roots) != 1:
        raise ValueError(f'Expected one PUNet Gaussian noisy root; checked {candidates}. '
                         'Use --punet_noisy_root to select it.')
    return roots.pop()


def validate_scene_grid(scenes):
    for family, expected_count in SCENE_COUNTS.items():
        jobs = [s for s in scenes if s['dataset'] == family]
        cases = {(s['points'], s['noise']) for s in jobs}
        by_points = [{s['noise'] for s in jobs if s['points'] == n} for n in (10000, 50000)]
        if (len(jobs) != expected_count or len(cases) != expected_count
                or {s['points'] for s in jobs} != {10000, 50000}
                or by_points[0] != by_points[1] or len(by_points[0]) != expected_count // 2):
            raise ValueError(f'{family}: expected {expected_count} distinct scenes, '
                             f'10k/50k with matching noise levels; found {sorted(cases)}')
        if not set(EFFICIENCY_CASES).issubset(cases):
            raise ValueError(f'{family}: missing required 10k/1% or 50k/3% scene')


def discover_scenes(data_root, *, punet_noisy_root=None, other_noise_root=None, pcnet_noisy_root=None,
                    punet_root=None, pcnet_root=None):
    data_root = Path(data_root).expanduser().resolve()
    roots = dict(punet=dataset_root(data_root, 'PUNet', punet_root),
                 pcnet=dataset_root(data_root, 'PCNet', pcnet_root))
    gaussian = gaussian_root(data_root, punet_noisy_root)
    other = Path(other_noise_root or data_root / 'other-noise').expanduser().resolve()
    pcnet = Path(pcnet_noisy_root or data_root / 'PCNet/noisy').expanduser().resolve()
    candidates, ignored = [], []
    for root, fixed_family in ((gaussian, 'punet_gaussian'), (other, None), (pcnet, 'pcnet_gaussian')):
        for directory in xyz_directories(root):
            if fixed_family is None:
                family, reason = other_family(directory, root)
                if family is None:
                    ignored.append(dict(path=str(directory), reason=reason))
                    continue
            else:
                family = fixed_family
                other_label, reason = other_family(directory, root)
                if (other_label is not None or reason == 'excluded_laplacian'
                        or not gaussian_scene(directory, root, family)):
                    ignored.append(dict(path=str(directory), reason='not_gaussian_scene_name'))
                    continue
            points, noise = parse_scene(directory, root)
            if points not in (10000, 50000):
                ignored.append(dict(path=str(directory), reason='not_requested_resolution'))
                continue
            candidates.append((family, directory, points, noise))
    scenes, seen, hash_cache = [], set(), {}
    for family, noisy_dir, points, noise in candidates:
        key = family, points, noise
        if key in seen:
            raise ValueError(f'Duplicate scene {key}: {noisy_dir}')
        seen.add(key)
        source = roots['pcnet' if family == 'pcnet_gaussian' else 'punet']
        clean_dir, mesh_dir = source / f'pointclouds/test/{points}_poisson', source / 'meshes/test'
        if not clean_dir.is_dir():
            raise FileNotFoundError(f'Missing clean directory: {clean_dir}')
        clean = {p.stem: p.resolve() for p in clean_dir.glob('*.xyz')}
        noisy = {p.stem: p.resolve() for p in noisy_dir.glob('*.xyz')}
        if not clean or set(clean) != set(noisy):
            raise ValueError(f'Incomplete clean/noisy pairing in {noisy_dir}: '
                             f'missing noisy={sorted(set(clean) - set(noisy))}, '
                             f'missing clean={sorted(set(noisy) - set(clean))}')
        files = list(clean.values()) + list(noisy.values())
        for name in sorted(clean):
            mesh = mesh_dir / f'{name}.off'
            if not mesh.is_file():
                raise FileNotFoundError(f'Missing P2M mesh: {mesh}')
            files.append(mesh.resolve())
        hashes = {}
        for path in files:
            text = str(path)
            if text not in hash_cache:
                hash_cache[text] = file_sha256(path)
            hashes[text] = hash_cache[text]
        scenes.append(dict(dataset=family, condition=f'{family}__{points}_poisson_{noise:g}',
                           points=points, noise=noise, noisy_dir=str(noisy_dir.resolve()),
                           clean_root=str(clean_dir.parent), mesh_root=str(mesh_dir.parent),
                           expected_clouds=len(clean), expected_names=sorted(clean),
                           input_files_sha256=hashes, evaluate_sor_both=False, measure_sor_efficiency=False,
                           measure_efficiency=family in OTHER_FAMILIES and (points, noise) in EFFICIENCY_CASES,
                           save_xyz=family in ('punet_gaussian', 'pcnet_gaussian')
                           and (points, noise) == (50000, 0.03)))
    validate_scene_grid(scenes)
    return sorted(scenes, key=lambda s: (FAMILIES.index(s['dataset']), s['points'], s['noise'])), ignored


def validate_plan(plan):
    expected = {'teacher_4': ('teacher', 4), 'student_baseline': ('student', 4),
                'student_local_endpoint': ('student', 4)}
    variants = plan['variants']
    if (plan.get('schema_version') != 4 or plan.get('benchmark_mode') != MODE
            or len(variants) != 3
            or {v['id']: (v['kind'], v['steps']) for v in variants} != expected
            or plan['settings'].get('p2m_min_triangle_area') != 0.0
            or plan['settings'].get('sor_enabled') is not False
            or plan['settings'].get('surface_projection_enabled') is not False):
        raise ValueError('Expected schema4, Teacher4/Vanilla4/Method4 and P2M min_triangle_area=0.0')
    grids = {name: {} for name in expected}
    for job in plan['jobs']:
        name = job['variant']['id']
        if name not in grids or job['condition'] in grids[name]:
            raise ValueError('Duplicate or unexpected model/scene job')
        if job['variant'] != next(v for v in variants if v['id'] == name):
            raise ValueError('Job checkpoint differs from the selected model')
        family = job['dataset']
        if family not in FAMILIES:
            raise ValueError(f'Unexpected dataset family: {family}')
        expected_timing = family in OTHER_FAMILIES and (job['points'], job['noise']) in EFFICIENCY_CASES
        expected_xyz = family in ('punet_gaussian', 'pcnet_gaussian') and (job['points'], job['noise']) == (50000, 0.03)
        if (job['config'].get('sor_enable') is not False
                or job['config'].get('surface_projection', {}).get('enable', False)
                or job['evaluate_sor_both'] or job['measure_sor_efficiency']
                or job['measure_efficiency'] != expected_timing or job['save_xyz'] != expected_xyz):
            raise ValueError('SOR, efficiency or XYZ scope differs from the requested protocol')
        grids[name][job['condition']] = {k: v for k, v in job.items() if k != 'variant'}
    reference = grids['teacher_4']
    if not reference or any(grid != reference for grid in grids.values()):
        raise ValueError('All models require identical data/configs/scene settings')
    validate_scene_grid(list(reference.values()))


def validate_predictions(output, job, manifest):
    records = manifest.get('prediction_files', {})
    actual = {p.stem for p in (output / 'predictions').glob('*.xyz')}
    if not job['save_xyz']:
        if records or actual:
            raise ValueError(f'Unexpected XYZ exports: {output}')
        return
    if set(records) != set(job['expected_names']):
        raise ValueError(f'Incomplete XYZ export set: {output}')
    if actual != set(records):
        raise ValueError(f'Unexpected/missing XYZ files: {output}')
    for name, record in records.items():
        expected_path = f'predictions/{name}.xyz'
        path = output / expected_path
        if (record.get('path') != expected_path or not path.is_file()
                or path.stat().st_size != record['bytes'] or file_sha256(path) != record['sha256']
                or record['points'] != job['points'] or record['coordinate_space'] != 'world'
                or record['sor_enabled'] is not False or record['quality_repeat'] != 0):
            raise ValueError(f'Invalid or changed exported XYZ: {path}')


def validate_result(root, job, settings):
    result = read_scene(root, job, settings)
    _, manifest, _, _ = result
    protocol = manifest['quality_protocol']
    if (protocol.get('p2m_min_triangle_area') != 0.0 or protocol.get('sor_enabled') is not False
            or protocol.get('surface_projection_enabled') is not False):
        raise ValueError(f'Metric/postprocessing protocol mismatch: {job["condition"]}')
    validate_predictions(root / job['variant']['id'] / job['condition'], job, manifest)
    return result


def build_report(root, plan):
    validate_plan(plan)
    rows, per_cloud, timings, predictions, inputs, environments = [], [], [], [], {}, []
    for job in plan['jobs']:
        stats, manifest, quality, raw_timing = validate_result(root, job, plan['settings'])
        fingerprints = manifest['input_sha256'], manifest['mesh_sha256']
        if inputs.setdefault(job['condition'], fingerprints) != fingerprints:
            raise ValueError(f'Input/mesh fingerprints differ across models: {job["condition"]}')
        if environments and manifest['environment'] != environments[0]:
            raise ValueError('Hardware/software/precision settings differ between jobs')
        if not environments:
            environments.append(manifest['environment'])
        variant = job['variant']
        measured = job['measure_efficiency']
        identity = dict(dataset=job['dataset'], condition=job['condition'], variant=variant['id'],
                        points=job['points'], noise=job['noise'], sor_enabled=False,
                        p2m_min_triangle_area=0.0)
        row = dict(identity, steps=variant['steps'], checkpoint_epoch=manifest['checkpoint_epoch'],
                   parameters=manifest['parameters'], parameters_m=manifest['parameters'] / 1e6,
                   measure_efficiency=measured, timing_scope='whole_cloud_inference',
                   save_xyz=job['save_xyz'])
        row.update({k: v for k, v in stats.items() if k not in ('complete', 'round_mean_ms')})
        row['latency_mean_seconds'] = stats['latency_mean_ms'] / 1000 if measured else None
        row['core_latency_mean_seconds'] = row['latency_mean_seconds']
        row['sor_overhead_mean_seconds'] = 0.0 if measured else None
        row['latency_std_seconds'] = stats['latency_std_ms'] / 1000 if measured else None
        row['latency_mean_std_seconds'] = (f'{row["latency_mean_seconds"]:.3f} ± '
                                           f'{row["latency_std_seconds"]:.3f}' if measured else '')
        rows.append(row)
        per_cloud.extend(dict(identity, **q) for q in quality)
        timings.extend(dict(identity, sor_in_timing=False, core_latency_ms=float(t['latency_ms']),
                            sor_overhead_ms=0.0, **t) for t in raw_timing)
        for name, record in manifest.get('prediction_files', {}).items():
            predictions.append(dict(identity, name=name, **record,
                                    result_path=(Path(variant['id']) / job['condition'] / record['path']).as_posix()))
    efficiency = [r for r in rows if r['measure_efficiency']]
    if (len(rows) != 114 or len(efficiency) != 18
            or any(sum(r['variant'] == v['id'] for r in efficiency) != 6 for v in plan['variants'])):
        raise ValueError('Expected 114 quality rows and 18 efficiency rows (6 per model)')
    grouped = {}
    for row in rows:
        if row['condition'] not in grouped:
            grouped[row['condition']] = {k: row[k] for k in ('dataset', 'condition', 'points', 'noise',
                                                            'sor_enabled', 'p2m_min_triangle_area', 'clouds')}
        for field in ('cd_x1e4', 'p2m_x1e4', 'latency_mean_seconds', 'latency_std_seconds',
                      'latency_mean_std_seconds', 'parameters_m', 'peak_allocated_gib', 'peak_reserved_gib'):
            grouped[row['condition']][f'{row["variant"]}_{field}'] = row[field]
    write_csv(root / 'summary.csv', rows)
    write_csv(root / 'efficiency.csv', efficiency)
    write_csv(root / 'comparison.csv', list(grouped.values()))
    write_csv(root / 'per_cloud.csv', per_cloud)
    write_csv(root / 'timing_runs.csv', timings)
    write_csv(root / 'predictions.csv', predictions)
    write_json(root / 'summary.json', dict(complete=True, settings=plan['settings'],
                                          environment=environments[0], results=rows,
                                          exported_xyz_files=len(predictions)))
    lines = ['# Teacher4 / Vanilla4 / Method4', '',
             'SOR off; surface projection off; bidirectional P2M min_triangle_area=0.0.',
             'CD/P2M x1e4, lower is better. Unmeasured efficiency fields are empty.', '',
             '| Dataset | Scene | Model | CD | P2M | Seconds/cloud | Peak allocated GiB | XYZ |',
             '|---|---|---|---:|---:|---:|---:|---|']
    for row in rows:
        peak = f'{row["peak_allocated_gib"]:.4f}' if row['measure_efficiency'] else '—'
        lines.append(f'| {row["dataset"]} | {row["points"]}, {row["noise"]:.4%} | '
                     f'{row["variant"]} | {row["cd_x1e4"]:.4f} | {row["p2m_x1e4"]:.4f} | '
                     f'{row["latency_mean_std_seconds"] or "—"} | {peak} | '
                     f'{"predictions/" if row["save_xyz"] else "—"} |')
    (root / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return rows
