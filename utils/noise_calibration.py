"""CPU-only planning and paired quality reports for the PUNet sigma0 ablation."""

from itertools import product
import json
import math
from pathlib import Path
from statistics import mean

from utils.denoise_benchmark_report import read_csv, summarize, write_csv, write_json
from utils.student4_full_benchmark import other_family
from utils.teacher4_generalization import dataset_root, file_sha256, parse_scene, scene_job, xyz_directories


MODE = 'noise_calibration'
SCHEMA = 5
FACTORS = {'punet_cov': math.sqrt(1.18 / 3), 'punet_discrete': 1 / math.sqrt(5),
           'punet_uniform_ball': 1 / math.sqrt(5)}
SCENES = tuple(product(FACTORS, (10000, 50000), (0.01, 0.03)))
GROUPS = ('A', 'B', 'C')
MODELS = {'teacher_10': ('teacher', 10), 'teacher_4': ('teacher', 4),
          'student_baseline': ('student', 4), 'student_local_endpoint': ('student', 4)}
CLOUDS = 20
QUALITY_ONLY = dict(measure_efficiency=False, measure_sor_efficiency=False,
                    evaluate_sor_both=False, save_xyz=False)
PROTOCOL = dict(p2m_min_triangle_area=0.0, sor_enabled=False, surface_projection_enabled=False)
METRICS = ('cd_x1e4', 'p2m_x1e4', 'score')


def inference_sigma(family, mode, nominal, radius):
    """Convert the directory label to the scalar passed to either model."""
    if family not in FACTORS or mode not in GROUPS:
        raise ValueError(f'Unknown noise family or calibration: {family}, {mode}')
    if not all(math.isfinite(x) and x > 0 for x in (nominal, radius)):
        raise ValueError('Nominal noise and the clean normalization radius must be finite and positive')
    sigma = nominal if mode == 'A' else nominal * FACTORS[family]
    if mode == 'C':
        sigma /= radius
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError('Invalid calibrated sigma0')
    return sigma


def discover_scenes(data_root, *, other_noise_root=None, punet_root=None):
    data = Path(data_root).expanduser().resolve()
    base = dataset_root(data, 'PUNet', punet_root)
    other = Path(other_noise_root or data / 'other-noise').expanduser().resolve()
    selected, ignored = {}, []
    for directory in xyz_directories(other):
        family, reason = other_family(directory, other)
        if family is None:
            ignored.append(dict(path=str(directory), reason=reason))
            continue
        key = (family, *parse_scene(directory, other))
        if key not in SCENES:
            ignored.append(dict(path=str(directory), reason='outside_calibration_grid'))
            continue
        if key in selected:
            raise ValueError(f'Duplicate scene {key}: {selected[key]} and {directory}')
        selected[key] = directory.resolve()
    missing = set(SCENES) - selected.keys()
    if missing:
        raise ValueError(f'Missing calibration scenes: {sorted(missing)}')

    scenes, cache = [], {}
    clean_root, mesh_root = base / 'pointclouds/test', base / 'meshes'
    for family, points, noise in SCENES:
        noisy_dir = selected[family, points, noise]
        clean_dir = clean_root / f'{points}_poisson'
        clean = {p.stem: p for p in clean_dir.glob('*.xyz')}
        noisy = {p.stem: p for p in noisy_dir.glob('*.xyz')}
        if len(clean) != CLOUDS or clean.keys() != noisy.keys():
            raise ValueError(f'Expected {CLOUDS} paired clouds in {clean_dir} and {noisy_dir}, '
                             f'found {len(clean)} clean, {len(noisy)} noisy, '
                             f'unmatched={sorted(clean.keys() ^ noisy.keys())}')
        hashes = {}
        for name in sorted(clean):
            for path in (noisy[name], clean[name], mesh_root / 'test' / f'{name}.off'):
                key = str(path.resolve(strict=True))
                if key not in cache:
                    cache[key] = file_sha256(path)
                hashes[key] = cache[key]
        scenes.append(dict(dataset=family, condition=f'{family}__{points}_poisson_{noise:g}',
                           points=points, noise=noise, noisy_dir=str(noisy_dir),
                           clean_root=str(clean_root), mesh_root=str(mesh_root),
                           expected_clouds=CLOUDS, expected_names=sorted(clean),
                           input_files_sha256=hashes, **QUALITY_ONLY))
    return scenes, ignored


def make_jobs(scenes, variants, config):
    # Only the output key and the inference scalar vary between calibration groups.
    return [dict(scene_job(scene, variant, config), calibration=mode,
                 condition=f'{scene["condition"]}__{mode}')
            for scene in scenes for variant in variants for mode in GROUPS]


def validate_plan(plan):
    settings = plan['settings']
    required = dict(warmup=0, repeats=0, vote_times=1, patch_batch=1, factors=FACTORS, **PROTOCOL)
    if (plan.get('benchmark_mode') != MODE or plan.get('schema_version') != SCHEMA
            or any(settings.get(k) != v for k, v in required.items())):
        raise ValueError('Expected the quality-only A/B/C protocol')
    variants = {v['id']: v for v in plan['variants']}
    if (len(plan['variants']) != len(MODELS)
            or {k: (v['kind'], v['steps']) for k, v in variants.items()} != MODELS
            or variants['teacher_10']['checkpoint'] != variants['teacher_4']['checkpoint']
            or variants['teacher_10']['checkpoint_sha256'] != variants['teacher_4']['checkpoint_sha256']
            or len({v['checkpoint_sha256'] for v in variants.values()}) != 3):
        raise ValueError('Expected one teacher at 10 and 4 steps and two distinct Student4 checkpoints')
    remaining = set(product(SCENES, MODELS, GROUPS))
    reference = {}
    for job in plan['jobs']:
        scene = (job['dataset'], job['points'], job['noise'])
        model, mode = job['variant']['id'], job['calibration']
        key = scene, model, mode
        if key not in remaining or job['variant'] != variants[model]:
            raise ValueError(f'Duplicate or unexpected job: {key}')
        remaining.remove(key)
        config = job['config']
        data = config['dataset']['_base_']
        if (job['condition'] != f'{scene[0]}__{scene[1]}_poisson_{scene[2]:g}__{mode}'
                or job['expected_clouds'] != CLOUDS or len(set(job['expected_names'])) != CLOUDS
                or any(job.get(k) is not False for k in QUALITY_ONLY)
                or config['sor_enable'] or config['surface_projection']['enable']
                or data['TEST_NOISE'] != scene[2] or data['TEST_NOISY_PATH'] != job['noisy_dir']
                or data['TEST_RESOLUTION'] != f'{scene[1]}_poisson'
                or data['TEST_CLEAN_PATH'] != job['clean_root'] or data['TEST_MESH_ROOT'] != job['mesh_root']):
            raise ValueError(f'Invalid data selection or quality protocol: {key}')
        fixed = {k: v for k, v in job.items() if k not in ('condition', 'variant', 'calibration')}
        if reference.setdefault(scene, fixed) != fixed:
            raise ValueError(f'Inputs or config differ between paired jobs: {scene}')
    if remaining:
        raise ValueError(f'Missing {len(remaining)} calibration jobs')


def quality_summary(job, quality):
    """Check both fresh worker rows and CSV rows read back during resume/reporting."""
    result = summarize([], quality, job['points'], 0, expected_clouds=job['expected_clouds'],
                       measure_efficiency=False)
    if [r['name'] for r in quality] != job['expected_names']:
        raise ValueError('Unexpected cloud membership or order')
    sigmas = []
    for row in quality:
        sigma = float(row['sigma0'])
        expected = inference_sigma(job['dataset'], job['calibration'], job['noise'], float(row['clean_radius']))
        if (row['calibration'] != job['calibration'] or float(row['nominal_sigma']) != job['noise']
                or not math.isclose(sigma, expected, rel_tol=1e-12)):
            raise ValueError(f'Incorrect sigma0 or calibration for {job["condition"]}/{row["name"]}')
        sigmas.append(sigma)
    return dict(clouds=result['clouds'], sigma0_min=min(sigmas), sigma0_mean=mean(sigmas),
                sigma0_max=max(sigmas), **{key: result[key] for key in METRICS})


def validate_result(root, job, settings):
    output = Path(root) / job['variant']['id'] / job['condition']
    manifest = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
    saved = json.loads((output / 'summary.json').read_text(encoding='utf-8'))
    quality = read_csv(output / 'test_metrics.csv')
    summary = quality_summary(job, quality)
    if (manifest['job'] != job or manifest['settings'] != settings
            or any(manifest['quality_protocol'].get(k) != v for k, v in PROTOCOL.items())
            or any(set(manifest[k]) != set(job['expected_names']) for k in ('input_sha256', 'mesh_sha256'))
            or any(output.glob('timing_runs*.csv')) or (output / 'test_metrics_sor.csv').exists()
            or saved != dict(complete=True, **summary)):
        raise ValueError(f'Incompatible or incomplete calibration results: {output}')
    return summary, manifest, quality, []


def build_report(root, plan):
    """Only publish paired comparisons after validating every task and input."""
    validate_plan(plan)
    root = Path(root)
    rows, per_cloud, comparisons, by_model = [], [], [], []
    reference, results = {}, {}
    environment = None
    for job in plan['jobs']:
        summary, manifest, quality, _ = validate_result(root, job, plan['settings'])
        if environment is not None and manifest['environment'] != environment:
            raise ValueError('Environment changed between calibration jobs')
        environment = manifest['environment']
        scene = job['dataset'], job['points'], job['noise']
        family, points, noise = scene
        model, mode = job['variant']['id'], job['calibration']
        fingerprint = (manifest['input_sha256'], manifest['mesh_sha256'],
                       [(r['name'], float(r['clean_radius'])) for r in quality])
        if reference.setdefault(scene, fingerprint) != fingerprint:
            raise ValueError(f'Unpaired inputs, meshes or clean radii in {scene}: {model}/{mode}')
        identity = dict(dataset=family, points=points, nominal_sigma=noise, model=model,
                        calibration=mode, k=FACTORS[family])
        rows.append(dict(identity, **summary))
        per_cloud.extend(dict(identity, **r) for r in quality)
        results[scene, model, mode] = summary

    for scene in SCENES:
        scene_id = dict(dataset=scene[0], points=scene[1], nominal_sigma=scene[2])
        for model in MODELS:
            row = dict(scene_id, model=model)
            baseline = results[scene, model, 'A']
            for mode in GROUPS:
                current = results[scene, model, mode]
                row[f'{mode}_sigma0_mean'] = current['sigma0_mean']
                for metric in METRICS:
                    row[f'{mode}_{metric}'] = current[metric]
                    if mode != 'A':
                        ref = baseline[metric]
                        field = metric.split('_')[0]
                        row[f'{mode}_{field}_change_pct'] = 100 * (current[metric] / ref - 1) if ref else None
            comparisons.append(row)
        for mode in GROUPS:
            row = dict(scene_id, calibration=mode)
            for model in MODELS:
                for metric in METRICS:
                    row[f'{model}_{metric}'] = results[scene, model, mode][metric]
            by_model.append(row)

    write_csv(root / 'summary.csv', rows)
    write_csv(root / 'per_cloud.csv', per_cloud)
    write_csv(root / 'comparison.csv', comparisons)
    write_csv(root / 'model_comparison.csv', by_model)
    write_json(root / 'summary.json', dict(
        complete=True, benchmark_mode=MODE, scenes=len(SCENES), models=list(MODELS),
        groups=list(GROUPS), jobs=len(rows), cloud_evaluations=len(per_cloud),
        factors=FACTORS, sigma0=dict(A='nominal_sigma', B='nominal_sigma * k',
                                    C='nominal_sigma * k / clean_radius'),
        aggregation='equal clouds within each scene', score='cd_x1e4 + 0.3 * p2m_x1e4',
        change_pct='100 * (value / A - 1), negative is better, blank if A is zero',
        environment=environment, **PROTOCOL))
    print(f'Validated {len(rows)} jobs and {len(per_cloud)} cloud evaluations.', flush=True)
