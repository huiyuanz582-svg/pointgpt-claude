"""PUNet Gaussian quality-only grid, validation and ablation tables (no CUDA imports)."""

from pathlib import Path, PureWindowsPath
import re
from statistics import mean
from tempfile import TemporaryDirectory

from utils.denoise_benchmark_report import write_csv, write_json
from utils import gaussian_controls as controls
from utils.gaussian_ablation_models import EXPECTED_EPOCHS, HASHES, MODELS
from utils.student4_full_benchmark import (
    gaussian_root, gaussian_scene, other_family, validate_result as read_scene)
from utils.teacher4_generalization import dataset_root, file_sha256, parse_scene, xyz_directories


MODE = 'punet_gaussian_ablation'
FAMILY = 'punet_gaussian'
GRID = tuple((n, s) for n in (10000, 50000) for s in (0.01, 0.02, 0.025, 0.03))
CLOUDS = 20
COUNTS = dict(scenes=len(GRID), models=len(MODELS), jobs=len(GRID) * len(MODELS),
              quality_rows=len(GRID) * len(MODELS) * CLOUDS)
LABELS = dict(zip(MODELS, ('T10', 'T4', 'A0', 'A4', 'B2', 'B3')))
FLAGS = dict(measure_efficiency=False, measure_sor_efficiency=False,
             evaluate_sor_both=False, save_xyz=False)
PROTOCOL = dict(p2m_min_triangle_area=0.0, sor_enabled=False, surface_projection_enabled=False)
METRICS = ('cd_x1e4', 'p2m_x1e4', 'score')


def labels(mode):
    if mode == MODE:
        return LABELS
    if mode in controls.ROSTERS:
        return controls.ROSTERS[mode]
    raise ValueError(f'Unknown Gaussian ablation mode: {mode}')


def expected_counts(mode):
    models = len(labels(mode))
    jobs = len(GRID) * models
    return dict(scenes=len(GRID), models=models, jobs=jobs, quality_rows=jobs * CLOUDS)


def condition(n, noise):
    # Never round the 2.5% condition to an integer percentage.
    return f'{FAMILY}__{n}_poisson_{noise:g}'


def input_paths(job):
    folders = [(Path(job['noisy_dir']), '.xyz'),
               (Path(job['clean_root']) / f'{job["points"]}_poisson', '.xyz'),
               (Path(job['mesh_root']) / 'test', '.off')]
    for name in job['expected_names']:
        for directory, suffix in folders:
            yield (directory / (name + suffix)).resolve(strict=True)


def discover_scenes(data_root, *, punet_root=None, punet_noisy_root=None):
    data = Path(data_root).expanduser().resolve()
    source = dataset_root(data, 'PUNet', punet_root)
    root = gaussian_root(data, punet_noisy_root)
    selected = {}
    for directory in xyz_directories(root):
        if any(re.search(r'(^|[_-])pcnet([_-]|$)', part.lower())
               for part in directory.relative_to(root).parts):
            continue
        if not gaussian_scene(directory, root, FAMILY):
            continue
        other, reason = other_family(directory, root)
        if other or reason == 'excluded_laplacian':
            continue
        case = parse_scene(directory, root)
        if case not in GRID:
            continue
        if case in selected:
            raise ValueError(f'Duplicate PUNet Gaussian scene {case}: {selected[case]} and {directory}')
        selected[case] = directory.resolve()
    missing = set(GRID) - selected.keys()
    if missing:
        raise ValueError(f'Missing PUNet Gaussian scenes under {root}: {sorted(missing)}')

    scenes, cache = [], {}
    clean_root = source / 'pointclouds/test'
    for n, noise in GRID:
        noisy = selected[n, noise]
        clean = clean_root / f'{n}_poisson'
        names = sorted(p.stem for p in clean.glob('*.xyz'))
        if len(names) != CLOUDS or names != sorted(p.stem for p in noisy.glob('*.xyz')):
            raise ValueError(f'Expected {CLOUDS} matching clean/noisy XYZ files: {clean}, {noisy}')
        scene = dict(dataset=FAMILY, condition=condition(n, noise), points=n, noise=noise,
                     noisy_dir=str(noisy), clean_root=str(clean_root), mesh_root=str(source / 'meshes'),
                     expected_clouds=CLOUDS, expected_names=names, **FLAGS)
        hashes = {}
        for path in input_paths(scene):
            if path not in cache:
                cache[path] = file_sha256(path)
            hashes[str(path)] = cache[path]
        if len(hashes) != 3 * CLOUDS:
            raise ValueError(f'Aliased cloud or mesh paths: {noisy}')
        scene['input_files_sha256'] = hashes
        scenes.append(scene)
    return scenes


def validate_plan(plan):
    """Enforce one complete fixed roster and the same uncalibrated inference settings."""
    variants, settings = plan['variants'], plan['settings']
    mode = plan['benchmark_mode']
    if (plan.get('schema_version') != 1
            or tuple(v['id'] for v in variants) != tuple(labels(mode))
            or any(settings.get(k) != v or type(settings[k]) is not type(v) for k, v in PROTOCOL.items())
            or settings.get('sigma0') != 'nominal' or settings.get('measure_efficiency') is not False
            or settings['vote_times'] != 1 or settings['student_teacher_nodes'] != [0, 2, 5, 7, 10]
            or settings['teacher_step_size'] != 0.3 or settings['teacher_decay'] != 0.95
            or settings['student_eta'] != 1.0
            or settings['patch_batch'] != 1 or settings['seed'] != 0
            or settings['warmup'] != 0 or settings['repeats'] != 1):
        raise ValueError('Expected frozen Gaussian protocol with P2M min_triangle_area=0.0')
    indexed = {v['id']: v for v in variants}
    for role, variant in indexed.items():
        kind = 'teacher' if role.startswith('teacher_') else 'student'
        if variant['kind'] != kind or variant['steps'] != (10 if role == 'teacher_10' else 4):
            raise ValueError(f'Incorrect model type or step count: {role}')
        if mode in controls.ROSTERS:
            controls.check_variant(variant)
        elif variant['checkpoint_sha256'] != HASHES[role] or variant['expected_epoch'] != EXPECTED_EPOCHS[role]:
            raise ValueError(f'Incorrect checkpoint identity or step count: {role}')

    seen, reference = set(), {}
    for job in plan['jobs']:
        n, noise, role = job['points'], job['noise'], job['variant']['id']
        key = (n, noise, role)
        cfg = job['config']
        data = cfg['dataset']['_base_']
        if (key in seen or (n, noise) not in GRID or indexed.get(role) != job['variant']
                or job['dataset'] != FAMILY or job['condition'] != condition(n, noise)
                or job['expected_clouds'] != CLOUDS or len(set(job['expected_names'])) != CLOUDS
                or len(job['expected_names']) != CLOUDS or len(job['input_files_sha256']) != CLOUDS * 3):
            raise ValueError(f'Duplicate or invalid Gaussian ablation job: {key}')
        if (any(job.get(k) is not False for k in FLAGS) or 'calibration' in job
                or cfg.get('sor_enable') is not False or cfg['surface_projection']['enable'] is not False
                or data['DATASET'] != 'PUNet' or data['TEST_NOISE'] != noise
                or data['TEST_RESOLUTION'] != f'{n}_poisson'
                or data['TEST_NOISY_PATH'] != job['noisy_dir'] or data['TEST_CLEAN_PATH'] != job['clean_root']
                or data['TEST_MESH_ROOT'] != job['mesh_root']):
            raise ValueError(f'Expected quality only, nominal sigma, no SOR/projection/XYZ: {key}')
        scene = {k: v for k, v in job.items() if k != 'variant'}
        if reference.setdefault((n, noise), scene) != scene:
            raise ValueError(f'Data or config differs across models: {key}')
        seen.add(key)
    jobs = expected_counts(mode)['jobs']
    if len(seen) != jobs:
        raise ValueError(f'Expected all {jobs} model/scene jobs')
    if mode in controls.ROSTERS:
        controls.check_inputs([reference[case] for case in GRID])


def validate_result(root, job, settings):
    # Shared validator also recomputes means from unique, finite per-cloud rows,
    # checks counts, sigma, mesh membership and the actual P2M and SOR protocol.
    result = read_scene(root, job, settings)
    stats, manifest, _, timings = result
    role = job['variant']['id']
    if (timings or stats['timing_observations'] or manifest['checkpoint_epoch'] != job['variant']['expected_epoch']
            or set(manifest['input_sha256']) != set(job['expected_names'])):
        raise ValueError(f'Wrong checkpoint, observations or cloud set: {role}/{job["condition"]}')
    return result


def job_identity(job, mode):
    """Common columns of the per-scene and per-cloud CSV files."""
    variant = job['variant']
    role = variant['id']
    identity = dict(dataset=FAMILY, condition=job['condition'], points=job['points'], noise=job['noise'],
                    method=labels(mode)[role], variant=role, steps=variant['steps'],
                    checkpoint_epoch=variant['expected_epoch'], **PROTOCOL)
    if mode in controls.ROSTERS:
        identity.update(best_epoch=variant['best_epoch'], checkpoint_file=PureWindowsPath(variant['checkpoint']).name)
    return identity


def build_report(root, plan):
    """Rebuild solely from completed job records, without reading data or checkpoints."""
    validate_plan(plan)
    mode = plan['benchmark_mode']
    methods = labels(mode)
    rows, clouds, paired = [], [], {}
    fingerprints, environment = {}, None
    for job in plan['jobs']:
        stats, manifest, quality, _ = validate_result(root, job, plan['settings'])
        label = job['condition']
        keys = manifest['input_sha256'], manifest['mesh_sha256']
        if fingerprints.setdefault(label, keys) != keys:
            raise ValueError(f'Input/mesh fingerprints differ across models: {label}')
        if environment is not None and manifest['environment'] != environment:
            raise ValueError('Different hardware/software/precision settings across jobs')
        environment = manifest['environment']
        variant = job['variant']
        role = variant['id']
        identity = job_identity(job, mode)
        rows.append(dict(identity, checkpoint_sha256=variant['checkpoint_sha256'],
                         sigma0=job['noise'], clouds=stats['clouds'],
                         **{field: stats[field] for field in METRICS}))
        for q in quality:
            name = q['name']
            clouds.append(dict(identity, name=name, sigma0=float(q['sigma0']),
                               input_points=int(q['input_points']), output_points=int(q['output_points']),
                               cd_x1e4=float(q['cd_x1e4']), p2m_x1e4=float(q['p2m_x1e4']),
                               score=float(q['cd_x1e4']) + 0.3 * float(q['p2m_x1e4']),
                               input_sha256=keys[0][name], mesh_sha256=keys[1][name]))
        case = (job['points'], job['noise'])
        paired[role, case] = stats

    comparison = []
    for role, method in methods.items():
        row = dict(method=method, variant=role)
        for n, s in GRID:
            for field in METRICS[:2]:
                row[f'{n // 1000}K_{s * 100:g}pct_{field}'] = paired[role, (n, s)][field]
        for field in METRICS:
            row['mean_' + field] = mean(paired[role, case][field] for case in GRID)
        comparison.append(row)
    counts = dict(scenes=len(GRID), models=len(methods), jobs=len(rows), quality_rows=len(clouds))
    if counts != expected_counts(mode):
        raise ValueError('Incomplete per-cloud results')
    with TemporaryDirectory(dir=str(root)) as tmp:
        stage = Path(tmp)
        write_csv(stage / 'summary.csv', rows)
        write_csv(stage / 'per_cloud.csv', clouds)
        write_csv(stage / 'comparison.csv', comparison)
        write_json(stage / 'summary.json', dict(complete=True, benchmark_mode=mode, counts=counts,
                                              settings=plan['settings'], environment=environment, results=rows))
        for name in ('comparison.csv', 'per_cloud.csv', 'summary.csv', 'summary.json'):
            (stage / name).replace(root / name)
    print(f'Validated {len(rows)} jobs and {len(clouds)} per-cloud records.', flush=True)
    return rows
