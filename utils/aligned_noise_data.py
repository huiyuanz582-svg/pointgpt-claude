"""Generate a separate PUNet test set and audit the actual FP32 XYZ pairs."""

import hashlib
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np

from utils.denoise_benchmark_report import read_csv, write_csv, write_json
from utils.noise_calibration import ABD_SCENES, CLOUDS
from utils.teacher4_generalization import file_sha256


SEED = 0
VERSION = 1
COV_DIAGONAL = (1., .09, .09)
LIMITS = dict(cloud_sigma_relative=.05, scene_sigma_relative=.01, mean_norm_over_s=.1,
              covariance_standardized=.12, point_error_over_s=.001, probability_error=.03)
REPORTS = ('protocol.json', 'strength_per_cloud.csv', 'strength_summary.csv')


def _protocol():
    return dict(
        schema_version=VERSION, seed=SEED, numpy_version=np.__version__,
        grid=[list(scene) for scene in ABD_SCENES], clouds_per_scene=CLOUDS,
        rng='numpy.random.Generator(PCG64), one stream per shape and condition',
        subseed='First 8 SHA256 bytes, big endian, UTF-8: aligned-v1|0|{condition}|{name_without_extension}',
        coordinates='World XYZ in original order. FP32 clean + R * epsilon rounded to FP32, saved as %.9g.',
        radius='R = max norm from clean bounding-box midpoint',
        normalization='Read both XYZ as float32. Normalize separately by the same clean center and R.',
        sigma_eff='sqrt(trace(population covariance of normalized paired differences) / 3)',
        target='trace(theoretical covariance) / 3 = s^2 for each family, no post-sampling adjustment',
        aggregation='Unweighted mean over clouds, absolute relative error against nominal s',
        cov=dict(distribution='Custom Gaussian, world X major axis',
                 diagonal=list(COV_DIAGONAL), covariance='3 * s^2 * diag(diagonal) / sum(diagonal)'),
        discrete=dict(stationary=.4, probability_per_signed_axis=.1, step='sqrt(5) * s'),
        uniform_ball='Uniform sphere direction, radius sqrt(5) * s * U^(1/3), U uniform on [0,1)',
        limits=LIMITS, covariance_check='max absolute covariance error divided by target std_i * std_j',
        replay='Require identical FP32 XYZ from deterministic replay and bounded pointwise error.',
        probability_check='Discrete masses and uniform-ball volume CDF, absolute error')


def _subseed(condition, name):
    key = f'aligned-v{VERSION}|{SEED}|{condition}|{name}'.encode('utf-8')
    return int.from_bytes(hashlib.sha256(key).digest()[:8], 'big')


def _target_std(family, s):
    if family == 'punet_cov':
        return s * np.sqrt(3 * np.asarray(COV_DIAGONAL) / sum(COV_DIAGONAL))
    return np.full(3, s, dtype=np.float64)


def sample_noise(family, points, s, subseed):
    """Draw once in the clean unit sphere. Never rescale a realization by its sample SD."""
    rng = np.random.Generator(np.random.PCG64(subseed))
    if family == 'punet_cov':
        return rng.standard_normal((points, 3)) * _target_std(family, s)
    if family == 'punet_discrete':
        choices = np.vstack((np.eye(3), -np.eye(3), np.zeros((4, 3))))
        return choices[rng.integers(10, size=points)] * (math.sqrt(5) * s)
    if family == 'punet_uniform_ball':
        direction = rng.standard_normal((points, 3))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        return direction * (math.sqrt(5) * s * np.cbrt(rng.random((points, 1))))
    raise ValueError(f'Unknown aligned noise family: {family}')


def _read_xyz(path, points):
    raw = path.read_bytes()
    try:
        xyz = np.loadtxt(BytesIO(raw), dtype=np.float32, ndmin=2)
    except ValueError as exc:
        raise ValueError(f'Invalid XYZ: {path}: {exc}') from exc
    if xyz.shape != (points, 3) or not np.isfinite(xyz).all():
        raise ValueError(f'Expected {points} x 3 finite FP32 coordinates in {path}, got {xyz.shape}')
    return xyz, hashlib.sha256(raw).hexdigest()


def _frame(clean):
    # Same FP32 arithmetic as NormalizeUnitSphere.normalize / PairedEvalDataset.__getitem__.
    center = (clean.max(axis=0) + clean.min(axis=0)) / 2
    radius = np.sqrt(((clean - center) ** 2).sum(axis=1)).max()
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError('Invalid clean bounding sphere radius')
    return center, radius


def _measure(clean, noisy, center, radius, family, s, epsilon):
    """Audit after file round trip. Never substitute the sampled offsets for measured ones."""
    clean_norm = (clean - center) / radius
    noisy_norm = (noisy - center) / radius
    delta = noisy_norm.astype(np.float64) - clean_norm.astype(np.float64)
    if not np.isfinite(delta).all():
        raise ValueError('Non-finite normalized displacements')
    bias = delta.mean(axis=0)
    residual = delta - bias
    # Keep the reduction independent of BLAS thread settings during a later replay.
    covariance = np.einsum('ij,ik->jk', residual, residual) / len(delta)
    sigma = math.sqrt(np.trace(covariance) / 3)
    std = _target_std(family, s)
    cov_error = np.abs(covariance / np.outer(std, std) - np.eye(3)).max()
    error = np.linalg.norm(delta - epsilon, axis=1).max() / s
    distance = np.linalg.norm(delta, axis=1)
    tol = s * LIMITS['point_error_over_s']
    jump = math.sqrt(5) * s
    stationary = distance <= tol
    axial = (np.abs(delta) > tol).sum(axis=1) == 1
    stats = dict(clean_radius=float(radius), sigma_eff=sigma, sigma_ratio=sigma / s,
                 mean_norm_over_s=np.linalg.norm(bias) / s, covariance_standardized=cov_error,
                 point_error_over_s=error, distance_max=distance.max(), zero_fraction=stationary.mean(),
                 axial_fraction=axial.mean(), probability_error=0.)
    flags = []
    for i, axis in enumerate('xyz'):
        stats[f'mean_{axis}'] = bias[i]
        stats[f'std_{axis}'] = math.sqrt(covariance[i, i])
        for j in range(i, 3):
            stats[f'cov_{axis}{"xyz"[j]}'] = covariance[i, j]
        for sign, k in (('plus', 1), ('minus', -1)):
            stats[f'{axis}_{sign}_fraction'] = ((k * delta[:, i] > tol) & axial).mean()
    if family == 'punet_discrete':
        masses = [stats[f'{a}_{sign}_fraction'] for a in 'xyz' for sign in ('plus', 'minus')]
        stats['probability_error'] = max(abs(stationary.mean() - .4), max(abs(p - .1) for p in masses))
        if not (stationary | (axial & (np.abs(distance - jump) <= tol))).all():
            flags.append('invalid_discrete_jump')
    elif family == 'punet_uniform_ball':
        if distance.max() > jump + tol:
            flags.append('outside_ball')
        # For uniform volume the cubed fractional radius is uniform on [0, 1].
        volumes = np.sort((distance / jump) ** 3)
        lower = np.arange(len(volumes)) / len(volumes)
        stats['probability_error'] = max((volumes - lower).max(), (lower + 1 / len(volumes) - volumes).max())
    limit = LIMITS['cloud_sigma_relative']
    if not 1 - limit <= stats['sigma_ratio'] <= 1 + limit:
        flags.append('cloud_sigma_relative')
    for key in ('mean_norm_over_s', 'covariance_standardized', 'point_error_over_s', 'probability_error'):
        if stats[key] > LIMITS[key]:
            flags.append(key)
    return dict(stats, passed=not flags, flags='|'.join(flags))


def _summarize(identity, rows):
    ratios = [row['sigma_ratio'] for row in rows]
    failed = sum(not row['passed'] for row in rows)
    flags = ['failed_clouds'] if failed else []
    limit = LIMITS['scene_sigma_relative']
    if not 1 - limit <= np.mean(ratios) <= 1 + limit:
        flags.append('scene_sigma_relative')
    return dict(identity, clouds=len(rows), failed_clouds=failed, passed=not flags, flags='|'.join(flags),
                sigma_eff_mean=np.mean([row['sigma_eff'] for row in rows]),
                sigma_ratio_mean=np.mean(ratios), sigma_ratio_min=min(ratios), sigma_ratio_max=max(ratios))


def _sources(punet, hashes):
    sources, owners = {}, {}

    def register(path, label):
        # Mounted directories are supported. Two different shapes cannot share a file.
        info = path.stat()
        if not path.is_file() or info.st_size == 0:
            raise ValueError(f'Expected a non-empty file: {path}')
        identity = (info.st_dev, info.st_ino) if info.st_ino else path.resolve(strict=True)
        if owners.setdefault(identity, label) != label:
            raise ValueError(f'PUNet inputs alias the same file: {owners[identity]} and {label}')

    for points in sorted({points for _, points, _ in ABD_SCENES}):
        folder = punet / 'pointclouds/test' / f'{points}_poisson'
        # The real loader checks endswith('xyz') and strips the last four characters.
        files = sorted(p for p in folder.iterdir() if p.name.endswith('xyz'))
        if len(files) != CLOUDS or any(p.suffix != '.xyz' for p in files):
            raise ValueError(f'Expected exactly {CLOUDS} clean .xyz files in {folder}')
        sources[points] = {}
        for path in files:
            mesh = (punet / 'meshes/test' / f'{path.stem}.off').resolve(strict=True)
            register(path, ('clean', points, path.stem))
            register(mesh, ('mesh', path.stem))
            if str(mesh) not in hashes:
                hashes[str(mesh)] = file_sha256(mesh)
            clean, digest = _read_xyz(path, points)
            hashes[str(path.resolve(strict=True))] = digest
            center, radius = _frame(clean)
            sources[points][path.stem] = clean, center, radius, digest, hashes[str(mesh)]
    return sources


def _check_members(folder, names):
    members = list(folder.iterdir())
    if (any(p.is_symlink() or (p.is_file() and p.stat().st_nlink > 1) for p in members)
            or {p.name for p in members} != set(names)):
        raise ValueError(f'Unexpected members or links in aligned dataset: {folder}')


def _audit(punet, root, reuse, hashes, summaries, per_cloud):
    sources = _sources(punet, hashes)
    noisy = root / 'noisy'
    folders = [f'PUNet_{n}_poisson_{s:g}_{family[6:]}' for family, n, s in ABD_SCENES]
    if reuse:
        _check_members(noisy, folders)
    else:
        noisy.mkdir()
    for (family, points, s), folder in zip(ABD_SCENES, folders):
        condition = f'{family}__{points}_poisson_{s:g}'
        identity = dict(dataset=family, condition=condition, points=points, noise=s)
        target = noisy / folder
        names = {f'{name}.xyz' for name in sources[points]}
        if reuse:
            _check_members(target, names)
        else:
            target.mkdir()
        rows = []
        for name, (clean, center, radius, clean_hash, mesh_hash) in sources[points].items():
            path = target / f'{name}.xyz'
            subseed = _subseed(condition, name)
            epsilon = sample_noise(family, points, s, subseed)
            expected = (clean + radius * epsilon).astype(np.float32)
            if not reuse:
                with path.open('x', encoding='ascii', newline='\n') as handle:
                    np.savetxt(handle, expected, fmt='%.9g')
            actual, digest = _read_xyz(path, points)
            hashes[str(path.resolve(strict=True))] = digest
            if not np.array_equal(actual, expected):
                raise ValueError(f'Point order or FP32 values differ from deterministic replay: {path}')
            stats = _measure(clean, actual, center, radius, family, s, epsilon)
            row = dict(identity, name=name, subseed=subseed, clean_sha256=clean_hash,
                       mesh_sha256=mesh_hash, noisy_sha256=digest, **stats)
            rows.append(row)
            per_cloud.append(row)
        _check_members(target, names)
        summary = _summarize(identity, rows)
        summaries.append(summary)
        print(f'[audit] {condition}: sigma_eff={summary["sigma_eff_mean"]:.5%} '
              f'ratio={summary["sigma_ratio_mean"]:.6f} passed={summary["passed"]}', flush=True)
    _check_members(noisy, folders)
    failed = [row['condition'] for row in summaries if not row['passed']]
    if failed:
        raise ValueError(f'Noise audit failed for {failed}. See strength_per_cloud.csv and strength_summary.csv')


def prepare_dataset(punet_root, dataset_dir, *, reuse=False):
    """Create once. Reuse is read-only and replays all 480 draws against files on disk."""
    punet = Path(punet_root).resolve(strict=True)
    root = Path(dataset_dir)
    if root.is_symlink():
        raise ValueError(f'Refusing a symlink for the dataset: {root}')
    root = root.resolve()
    clean = punet / 'pointclouds/test'
    sources = {punet, clean, punet / 'meshes/test'} | {clean / f'{n}_poisson' for _, n, _ in ABD_SCENES}
    for source in sources:
        resolved = source.resolve()
        if root == resolved or resolved in root.parents or root in resolved.parents:
            raise ValueError(f'Aligned dataset must be isolated from original PUNet data: {root}')
    protocol = _protocol()
    manifest = dict(schema_version=VERSION, seed=SEED, punet_root=str(punet), input_files_sha256={}, passed=False)
    manifest_path = root / 'manifest.json'
    if reuse:
        _check_members(root, (*REPORTS, 'manifest.json', 'noisy'))
        previous = json.loads(manifest_path.read_text(encoding='utf-8'))
        if (previous.get('passed') is not True
                or json.loads((root / 'protocol.json').read_text(encoding='utf-8')) != protocol):
            raise ValueError('Reuse requires a passed audit with identical generation and validation protocol')
    else:
        root.mkdir(parents=True, exist_ok=False)
        write_json(root / 'protocol.json', protocol)
    summaries, per_cloud = [], []
    try:
        _audit(punet, root, reuse, manifest['input_files_sha256'], summaries, per_cloud)
        manifest['passed'] = True
    except BaseException as exc:
        manifest.update(error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        manifest.update(scene_count=len(summaries), pair_count=len(per_cloud))
        if not reuse:
            for filename, rows in (('strength_per_cloud.csv', per_cloud), ('strength_summary.csv', summaries)):
                if rows:
                    write_csv(root / filename, rows)
            manifest['reports_sha256'] = {name: file_sha256(root / name) for name in REPORTS
                                          if (root / name).is_file()}
            write_json(manifest_path, manifest)
    if reuse:
        manifest['reports_sha256'] = {name: file_sha256(root / name) for name in REPORTS}
        if manifest != previous:
            raise ValueError('Aligned input files, hashes or audit reports changed since generation')
        for filename, rows in (('strength_per_cloud.csv', per_cloud), ('strength_summary.csv', summaries)):
            saved = read_csv(root / filename)
            if saved != [{key: str(value) for key, value in row.items()} for row in rows]:
                raise ValueError(f'Saved audit differs from replay: {filename}')
    return manifest
