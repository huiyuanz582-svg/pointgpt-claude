"""CPU-only planning and paired quality reports for the PUNet sigma0 ablation."""

from collections import Counter
from copy import deepcopy
import csv
import hashlib
import io
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

from utils.denoise_benchmark_report import read_csv, summarize, write_csv, write_json
from utils.student4_full_benchmark import other_family
from utils.teacher4_generalization import dataset_root, file_sha256, parse_scene, scene_job, xyz_directories


MODE = 'noise_calibration'
SCHEMA = 5
FACTORS = {'punet_cov': math.sqrt(1.18 / 3), 'punet_discrete': 1 / math.sqrt(5),
           'punet_uniform_ball': 1 / math.sqrt(5)}
SCENES = tuple(product(FACTORS, (10000, 50000), (0.01, 0.03)))
GROUPS = ('A', 'B', 'C')
ABD_MODE = 'noise_calibration_abd'
ABD_SCENES = tuple(product(FACTORS, (10000, 50000), (0.01, 0.02, 0.025, 0.03)))
ABD_GROUPS = ('A', 'B', 'D')
ROUND2_SHA256 = 'c3906e324409a4a225e0f233c0340780b8185dee2cc2335a714ae6f96317e689'
MODELS = {'teacher_10': ('teacher', 10), 'teacher_4': ('teacher', 4),
          'student_baseline': ('student', 4), 'student_local_endpoint': ('student', 4)}
CLOUDS = 20
QUALITY_ONLY = dict(measure_efficiency=False, measure_sor_efficiency=False,
                    evaluate_sor_both=False, save_xyz=False)
PROTOCOL = dict(p2m_min_triangle_area=0.0, sor_enabled=False, surface_projection_enabled=False)
METRICS = ('cd_x1e4', 'p2m_x1e4', 'score')


def inference_sigma(family, mode, nominal, radius):
    """Convert the directory label to the scalar passed to either model."""
    if family not in FACTORS or mode not in GROUPS + ('D',):
        raise ValueError(f'Unknown noise family or calibration: {family}, {mode}')
    if not all(math.isfinite(x) and x > 0 for x in (nominal, radius)):
        raise ValueError('Nominal noise and the clean normalization radius must be finite and positive')
    if mode == 'D':
        return min(0.020, max(0.005, nominal))
    sigma = nominal if mode == 'A' else nominal * FACTORS[family]
    if mode == 'C':
        sigma /= radius
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError('Invalid calibrated sigma0')
    return sigma


def origin(job):
    """Classification for the A/B/D suite. Equivalent D rows reference the matching A result."""
    if job['calibration'] == 'D' and 0.005 <= job['noise'] <= 0.020:
        return 'same_as_A'
    if job['calibration'] in ('A', 'B') and job['noise'] in (0.01, 0.03):
        return 'round2'
    return 'new'


def discover_scenes(data_root, *, other_noise_root=None, punet_root=None, grid=SCENES):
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
        if key not in grid:
            ignored.append(dict(path=str(directory), reason='outside_calibration_grid'))
            continue
        if key in selected:
            raise ValueError(f'Duplicate scene {key}: {selected[key]} and {directory}')
        selected[key] = directory.resolve()
    missing = set(grid) - selected.keys()
    if missing:
        raise ValueError(f'Missing calibration scenes: {sorted(missing)}')

    scenes, cache = [], {}
    clean_root, mesh_root = base / 'pointclouds/test', base / 'meshes'
    for family, points, noise in grid:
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


def make_jobs(scenes, variants, config, groups=GROUPS):
    # Only the output key and the inference scalar vary between calibration groups.
    return [dict(scene_job(scene, variant, config), calibration=mode,
                 condition=f'{scene["condition"]}__{mode}')
            for scene in scenes for variant in variants for mode in groups]


def job_key(job):
    return (job['dataset'], job['points'], job['noise']), job['variant']['id'], job['calibration']


def validate_plan(plan):
    settings = plan['settings']
    abd = plan.get('benchmark_mode') == ABD_MODE
    required = dict(warmup=0, repeats=0, vote_times=1, patch_batch=1, factors=FACTORS, **PROTOCOL)
    if (plan.get('benchmark_mode') not in (MODE, ABD_MODE) or plan.get('schema_version') != SCHEMA
            or any(settings.get(k) != v for k, v in required.items())):
        raise ValueError('Expected the quality-only noise calibration protocol')
    variants = {v['id']: v for v in plan['variants']}
    if (len(plan['variants']) != len(MODELS)
            or {k: (v['kind'], v['steps']) for k, v in variants.items()} != MODELS
            or variants['teacher_10']['checkpoint'] != variants['teacher_4']['checkpoint']
            or variants['teacher_10']['checkpoint_sha256'] != variants['teacher_4']['checkpoint_sha256']
            or len({v['checkpoint_sha256'] for v in variants.values()}) != 3):
        raise ValueError('Expected one teacher at 10 and 4 steps and two distinct Student4 checkpoints')
    jobs = plan['jobs']
    if abd:
        if (plan.get('round2_sha256') != ROUND2_SHA256 or not settings.get('round2_environment')
                or any(origin(j) != 'new' for j in jobs)
                or any(origin(j) == 'new' for j in plan['reused_jobs'])):
            raise ValueError('Incorrect A/B/D job routing or round 2 reference')
        jobs = jobs + plan['reused_jobs']
    remaining = set(product(ABD_SCENES if abd else SCENES, MODELS, ABD_GROUPS if abd else GROUPS))
    reference = {}
    for job in jobs:
        key = job_key(job)
        scene, model, mode = key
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
    if any(output.glob('timing_runs*.csv')) or (output / 'test_metrics_sor.csv').exists():
        raise ValueError(f'Unexpected timing or SOR records: {output}')
    return validate_records(job, settings, manifest, saved, quality)


def validate_records(job, settings, manifest, saved, quality):
    summary = quality_summary(job, quality)
    if (manifest['job'] != job or manifest['settings'] != settings
            or any(manifest['quality_protocol'].get(k) != v for k, v in PROTOCOL.items())
            or any(set(manifest[k]) != set(job['expected_names']) for k in ('input_sha256', 'mesh_sha256'))
            or saved != dict(complete=True, **summary)):
        raise ValueError(f'Incompatible or incomplete calibration results: {job_key(job)}')
    if 'round2_environment' in settings:
        # Physical device selection and host metadata may differ across rounds.
        previous = settings['round2_environment']
        for key in ('torch', 'cuda', 'cudnn', 'pytorch3d', 'precision', 'matmul_tf32',
                    'cudnn_tf32', 'cudnn_benchmark', 'cudnn_deterministic'):
            if manifest['environment'][key] != previous[key]:
                raise ValueError(f'Incompatible round 2 runtime setting: {key}')
    return summary, manifest, quality, []


def _portable_job(job):
    """Compare resolved settings, checkpoint identities and file contents across mounts."""
    result = deepcopy(job)
    del result['variant']['checkpoint']
    for key in ('noisy_dir', 'clean_root', 'mesh_root'):
        del result[key]
    for key in ('TEST_CLEAN_PATH', 'TEST_NOISY_PATH', 'TEST_MESH_ROOT'):
        del result['config']['dataset']['_base_'][key]
    result['input_files_sha256'] = sorted((Path(p).name, h) for p, h in job['input_files_sha256'].items())
    return result


def read_round2(plan, data):
    """Read the verified original ZIP in memory. Never extract or execute its source files."""
    if hashlib.sha256(data).hexdigest() != ROUND2_SHA256:
        raise ValueError('Expected the original noise_calibration_20261223_080955_13022.zip, unchanged')
    with ZipFile(io.BytesIO(data)) as archive:
        old = json.loads(archive.read('plan.json'))
        validate_plan(old)
        previous = json.loads(archive.read('summary.json'))
        if old['benchmark_mode'] != MODE or not previous['complete']:
            raise ValueError('Incomplete round 2 calibration')
        settings = plan['settings']
        for key, value in old['settings'].items():
            if key not in ('extra_source_files', 'source_sha256', 'device') and settings[key] != value:
                raise ValueError(f'Changed between rounds: {key}')
        # Only the calibration entry point and helpers implement a new protocol.
        changed = {'tools/benchmark_noise_calibration.py', 'utils/noise_calibration.py'}
        for name, digest in old['settings']['source_sha256'].items():
            if name == 'tools/benchmark_teacher10_six.py':
                # The shared worker must be identical apart from preserving 0.025 in its fallback label.
                worker = archive.read('source/' + name).replace(b'\r\n', b'\n')
                digest = hashlib.sha256(worker.replace(b'{job["noise"]:.2f}', b'{job["noise"]:g}', 1)).hexdigest()
            if name not in changed and settings['source_sha256'].get(name) != digest:
                raise ValueError(f'Source changed since round 2: {name}')
        original = {job_key(j): j for j in old['jobs']}
        records = {}
        for job in plan['reused_jobs']:
            if origin(job) != 'round2':
                continue
            key = job_key(job)
            prior = original[key]
            if _portable_job(prior) != _portable_job(job):
                raise ValueError(f'Round 2 inputs, config or weights do not match: {key}')
            folder = f'{prior["variant"]["id"]}/{prior["condition"]}/'
            manifest = json.loads(archive.read(folder + 'manifest.json'))
            if manifest['environment'] != previous['environment']:
                raise ValueError(f'Inconsistent round 2 environment: {key}')
            saved = json.loads(archive.read(folder + 'summary.json'))
            raw = archive.read(folder + 'test_metrics.csv').decode('utf-8-sig')
            quality = list(csv.DictReader(io.StringIO(raw)))
            records[key] = validate_records(prior, old['settings'], manifest, saved, quality)
    if len(records) != 96:
        raise ValueError('Expected 96 distinct round 2 A/B results')
    return records, previous['environment']


def prepare_abd(plan, data):
    """The coordinator schedules only plan['jobs']. All other rows are resolved during reporting."""
    jobs = plan['jobs']
    plan.update(benchmark_mode=ABD_MODE, round2_sha256=ROUND2_SHA256,
                jobs=[j for j in jobs if origin(j) == 'new'],
                reused_jobs=[j for j in jobs if origin(j) != 'new'])
    _, environment = read_round2(plan, data)
    plan['settings']['round2_environment'] = environment
    validate_plan(plan)


def build_report(root, plan, *, round2_data=None):
    """Only publish paired comparisons after validating every task and input."""
    validate_plan(plan)
    root = Path(root)
    abd = plan['benchmark_mode'] == ABD_MODE
    grid, groups = (ABD_SCENES, ABD_GROUPS) if abd else (SCENES, GROUPS)
    records = {}
    if abd:
        snapshot = root / 'round2.zip'
        data = snapshot.read_bytes() if round2_data is None else round2_data
        records, previous = read_round2(plan, data)
        if previous != plan['settings']['round2_environment']:
            raise ValueError('Round 2 environment metadata mismatch')
        if round2_data is not None:
            temporary = root / 'round2.zip.tmp'
            temporary.write_bytes(data)
            temporary.replace(snapshot)
    rows, per_cloud, comparisons, by_model = [], [], [], []
    reference, results = {}, {}
    environment = None
    for job in plan['jobs']:
        record = validate_result(root, job, plan['settings'])
        records[job_key(job)] = record
        manifest = record[1]
        if environment is not None and manifest['environment'] != environment:
            raise ValueError('Environment changed between calibration jobs')
        environment = manifest['environment']
    jobs = {job_key(j): j for j in plan['jobs'] + plan.get('reused_jobs', [])}
    for scene, model, mode in product(grid, MODELS, groups):
        job = jobs[scene, model, mode]
        source = origin(job) if abd else 'new'
        measured = 'A' if source == 'same_as_A' else mode
        summary, manifest, quality, _ = records[scene, model, measured]
        if source == 'same_as_A':
            # Keep original measurements intact. Only the logical label changes.
            quality = [dict(r, calibration='D') for r in quality]
            if quality_summary(job, quality) != summary:
                raise ValueError(f'D differs from A for {scene}/{model}')
        family, points, noise = scene
        fingerprint = (manifest['input_sha256'], manifest['mesh_sha256'],
                       [(r['name'], float(r['clean_radius'])) for r in quality])
        if reference.setdefault(scene, fingerprint) != fingerprint:
            raise ValueError(f'Unpaired inputs, meshes or clean radii in {scene}: {model}/{mode}')
        identity = dict(dataset=family, points=points, nominal_sigma=noise, model=model,
                        calibration=mode, k=FACTORS[family])
        if abd:
            source_job = jobs[scene, model, measured]
            identity.update(origin=source, source_round=2 if origin(source_job) == 'round2' else 3,
                            source_calibration=measured, source_condition=source_job['condition'])
        rows.append(dict(identity, **summary))
        per_cloud.extend(dict(identity, **r) for r in quality)
        results[scene, model, mode] = summary

    for scene in grid:
        scene_id = dict(dataset=scene[0], points=scene[1], nominal_sigma=scene[2])
        for model in MODELS:
            row = dict(scene_id, model=model)
            baseline = results[scene, model, 'A']
            for mode in groups:
                current = results[scene, model, mode]
                if abd:
                    row[f'{mode}_origin'] = origin(jobs[scene, model, mode])
                row[f'{mode}_sigma0_mean'] = current['sigma0_mean']
                for metric in METRICS:
                    row[f'{mode}_{metric}'] = current[metric]
                    if mode != 'A':
                        ref = baseline[metric]
                        field = metric.split('_')[0]
                        row[f'{mode}_{field}_change_pct'] = 100 * (current[metric] / ref - 1) if ref else None
            if abd:
                for metric in METRICS:
                    b_value, d_value = (results[scene, model, group][metric] for group in ('B', 'D'))
                    field = metric.split('_')[0]
                    row[f'B_vs_D_{field}_change_pct'] = 100 * (b_value / d_value - 1) if d_value else None
            comparisons.append(row)
        for mode in groups:
            row = dict(scene_id, calibration=mode)
            if abd:
                row['origin'] = origin(jobs[scene, 'teacher_10', mode])
            for model in MODELS:
                for metric in METRICS:
                    row[f'{model}_{metric}'] = results[scene, model, mode][metric]
            by_model.append(row)

    write_csv(root / 'summary.csv', rows)
    write_csv(root / 'per_cloud.csv', per_cloud)
    write_csv(root / 'comparison.csv', comparisons)
    write_csv(root / 'model_comparison.csv', by_model)
    formulas = dict(A='nominal_sigma', B='nominal_sigma * k')
    extra = {}
    if abd:
        formulas['D'] = 'clip(nominal_sigma, 0.005, 0.020)'
        counts = dict(Counter(row['origin'] for row in rows))
        if counts != dict(new=144, round2=96, same_as_A=48) or len(per_cloud) != 5760:
            raise ValueError('Incomplete A/B/D report')
        extra.update(origin_counts=counts, round2_sha256=plan['round2_sha256'],
                     round2_environment=previous, logical_rows=len(rows), logical_cloud_rows=len(per_cloud),
                     distinct_measured_jobs=len(records), new_cloud_evaluations=len(plan['jobs']) * CLOUDS,
                     B_vs_D_change_pct='100 * (B / D - 1), negative favors B, blank if D is zero')
    else:
        formulas['C'] = 'nominal_sigma * k / clean_radius'
    write_json(root / 'summary.json', dict(
        complete=True, benchmark_mode=plan['benchmark_mode'], scenes=len(grid), models=list(MODELS),
        groups=list(groups), jobs=len(plan['jobs']), cloud_evaluations=len(plan['jobs']) * CLOUDS,
        factors=FACTORS, sigma0=formulas,
        aggregation='equal clouds within each scene', score='cd_x1e4 + 0.3 * p2m_x1e4',
        change_pct='100 * (value / A - 1), negative is better, blank if A is zero',
        environment=environment, **PROTOCOL, **extra))
    print(f'Validated {len(rows)} result rows and {len(per_cloud)} cloud rows. '
          f'Scheduled jobs: {len(plan["jobs"])}.', flush=True)
