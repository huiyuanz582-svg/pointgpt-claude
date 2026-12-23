"""Measure paired XYZ perturbations on the Student4 evaluation grid (CPU only)."""

import argparse
from datetime import datetime
import hashlib
from io import BytesIO
import math
import os
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.denoise_benchmark_report import write_csv, write_json
from utils.student4_full_benchmark import (
    FAMILIES, gaussian_root, gaussian_scene, other_family, validate_scene_grid)
from utils.teacher4_generalization import parse_scene, xyz_directories


def clean_root(data_root, name, override):
    # The evaluation helper also requires meshes. An XYZ audit only needs the points.
    candidates = ([override] if override else
                  [data_root / name, data_root / 'ScoreDenoise' / name])
    roots = {(path / 'pointclouds/test').resolve() for path in candidates
             if (path / 'pointclouds/test').is_dir()}
    if len(roots) != 1:
        raise ValueError(f'Expected one {name} root with pointclouds/test in {candidates}. '
                         f'Use --{name.lower()}_root to select it.')
    return roots.pop()


def discover(args):
    """Use the benchmark folder conventions, without model, mesh or checkpoint checks."""
    data = args.data_root.expanduser().resolve()
    clean = {'punet': clean_root(data, 'PUNet', args.punet_root),
             'pcnet': clean_root(data, 'PCNet', args.pcnet_root)}
    sources = [(gaussian_root(data, args.punet_noisy_root), 'punet_gaussian'),
               (args.other_noise_root or data / 'other-noise', None),
               (args.pcnet_noisy_root or data / 'PCNet/noisy', 'pcnet_gaussian')]
    scenes, ignored = [], []
    for root, fixed in sources:
        for directory in xyz_directories(root):
            family, reason = other_family(directory, root)
            if fixed:
                if family or reason == 'excluded_laplacian' or not gaussian_scene(directory, root, fixed):
                    ignored.append(dict(path=str(directory), reason='not_gaussian_scene_name'))
                    continue
                family = fixed
            if not family:
                ignored.append(dict(path=str(directory), reason=reason))
                continue
            points, noise = parse_scene(directory, root)
            if points not in (10000, 50000):
                ignored.append(dict(path=str(directory), reason='not_requested_resolution'))
                continue
            target = clean[family.split('_')[0]] / f'{points}_poisson'
            if not target.is_dir():
                raise FileNotFoundError(f'Missing clean directory: {target}')
            names = {p.name for p in target.glob('*.xyz') if p.is_file()}
            inputs = {p.name for p in directory.glob('*.xyz') if p.is_file()}
            if not names or names != inputs:
                raise ValueError(f'Incomplete pairing: {target} vs {directory}. '
                                 f'Missing noisy={sorted(names - inputs)}, missing clean={sorted(inputs - names)}')
            scenes.append(dict(dataset=family, points=points, noise=noise, clean_dir=str(target),
                               noisy_dir=str(directory.resolve()), files=sorted(names)))
    validate_scene_grid(scenes)
    scenes.sort(key=lambda s: (FAMILIES.index(s['dataset']), s['points'], s['noise']))
    return scenes, ignored


def load_xyz(path, points):
    """Return float64 coordinates and the SHA-256 of the exact bytes parsed."""
    raw = Path(path).read_bytes()
    try:
        xyz = np.loadtxt(BytesIO(raw), dtype=np.float64, ndmin=2)
    except ValueError as exc:
        raise ValueError(f'Invalid XYZ file {path}: {exc}') from exc
    if xyz.shape != (points, 3) or not np.isfinite(xyz).all():
        raise ValueError(f'{path}: expected {points} x 3 finite coordinates, got {xyz.shape}')
    return xyz, hashlib.sha256(raw).hexdigest()


def measure_cloud(clean, noisy, nominal):
    """Measure original row correspondences. Never register, reorder or match nearest points."""
    if (clean.shape != noisy.shape or clean.ndim != 2 or clean.shape[1] != 3 or not len(clean)
            or not math.isfinite(nominal) or nominal <= 0):
        raise ValueError('Expected matching non-empty N x 3 clouds and a positive noise level')
    center = (clean.max(axis=0) + clean.min(axis=0)) / 2
    radius = float(np.linalg.norm(clean - center, axis=1).max())
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError('Invalid clean bounding sphere radius')
    # Same center and scale for both clouds, as in PairedEvalDataset.
    delta = (noisy - clean) / radius
    distance = np.linalg.norm(delta, axis=1)
    bias = delta.mean(axis=0)
    residual = delta - bias
    cov = residual.T @ residual / len(delta)
    sigma = math.sqrt(float(np.trace(cov)) / 3)
    rms = math.sqrt(float(np.mean(distance ** 2)))
    principal = np.sqrt(np.maximum(np.linalg.eigvalsh(cov), 0))
    p50, p95, p99 = np.percentile(distance, [50, 95, 99])
    tolerance = nominal * 1e-3
    stationary = distance <= tolerance
    axial = (np.abs(delta) > tolerance).sum(axis=1) == 1

    # E[||noisy_i - clean_j||^2] with independent, uniformly drawn i, j.
    shift = float(np.linalg.norm(bias))
    independent = math.sqrt(float(clean.var(axis=0).sum() + noisy.var(axis=0).sum())
                            / radius ** 2 + shift ** 2)
    pairing_ratio = rms / independent
    flags = []
    if pairing_ratio >= 0.5:
        flags.append('check_point_order_or_frame')
    if distance.max() > 8 * max(nominal, sigma):
        flags.append('extreme_displacement')
    if shift > 0.25 * nominal:
        flags.append('large_translation')
    if sigma <= tolerance:
        flags.append('near_zero_variation')

    row = dict(status='review' if flags else 'ok', flags='|'.join(flags),
               clean_radius=radius, sigma_eff=sigma, sigma_eff_pct=100 * sigma,
               sigma_ratio=sigma / nominal, rms_3d=rms, rms_axis=rms / math.sqrt(3),
               shift_norm=shift, pairing_ratio=pairing_ratio,
               distance_mean=distance.mean(), distance_p50=p50, distance_p95=p95,
               distance_p99=p99, distance_max=distance.max(), p95_ratio=p95 / nominal,
               zero_fraction=stationary.mean(), axial_fraction=axial.mean(),
               within_nominal_fraction=(distance <= nominal + tolerance).mean())
    axes = 'xyz'
    for i, axis in enumerate(axes):
        row[f'mean_{axis}'] = bias[i]
        row[f'std_{axis}'] = math.sqrt(cov[i, i])
        for j in range(i, 3):
            row[f'cov_{axis}{axes[j]}'] = cov[i, j]
    row.update(principal_std_min=principal[0], principal_std_mid=principal[1],
               principal_std_max=principal[2])
    return row


def summarize_scene(identity, rows):
    """Average per-cloud statistics, never pool coordinates across shapes."""
    if not rows:
        raise ValueError('A scene must have at least one cloud pair')
    family = identity['dataset']
    reference = None
    if family.endswith('_gaussian'):
        reference = 1.0
    elif family in ('punet_discrete', 'punet_uniform_ball'):
        reference = 1 / math.sqrt(5)
    suspect = sum(r['status'] != 'ok' for r in rows)
    summary = dict(identity, clouds=len(rows), review_clouds=suspect,
                   status='review' if suspect else 'ok', reference_ratio=reference)
    # Keep suspect rows in per_cloud.csv but do not present a partial or invalid scene mean.
    for key in ('sigma_eff', 'sigma_eff_pct', 'sigma_ratio', 'rms_3d', 'rms_axis', 'shift_norm',
                'std_x', 'std_y', 'std_z', 'principal_std_min', 'principal_std_mid',
                'principal_std_max', 'distance_mean', 'distance_p95', 'p95_ratio',
                'zero_fraction', 'axial_fraction',
                'within_nominal_fraction'):
        summary[key] = None if suspect else float(np.mean([r[key] for r in rows]))
    summary['sigma_ratio_std'] = None if suspect else float(np.std([r['sigma_ratio'] for r in rows]))
    return summary


def audit(scenes):
    clean_cache, per_cloud, summary = {}, [], []
    for scene in scenes:
        family, points, nominal = scene['dataset'], scene['points'], scene['noise']
        identity = dict(dataset=family, points=points, noise=nominal, nominal_pct=100 * nominal)
        rows = []
        for name in scene['files']:
            target = Path(scene['clean_dir']) / name
            source = Path(scene['noisy_dir']) / name
            if target not in clean_cache:
                clean_cache[target] = load_xyz(target, points)
            clean, clean_hash = clean_cache[target]
            noisy, noisy_hash = load_xyz(source, points)
            try:
                stats = measure_cloud(clean, noisy, nominal)
            except ValueError as exc:
                raise ValueError(f'{target} vs {source}: {exc}') from exc
            rows.append(dict(identity, name=name, clean_sha256=clean_hash, noisy_sha256=noisy_hash,
                             **stats))
            if stats['flags']:
                print(f'REVIEW {source}: {stats["flags"]}', flush=True)
        per_cloud.extend(rows)
        result = summarize_scene(identity, rows)
        summary.append(result)
        message = (f'sigma_eff={result["sigma_eff"]:.4%} ratio={result["sigma_ratio"]:.4f}'
                   if result['status'] == 'ok' else f'REVIEW {result["review_clouds"]} clouds')
        print(f'{family} {points} {nominal:g} ({len(rows)} clouds): {message}', flush=True)
    return summary, per_cloud


def save_report(output, scenes, ignored, summary, per_cloud):
    archive = output.parent / (output.name + '.zip')
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / 'per_cloud.csv', per_cloud)
    write_csv(output / 'summary.csv', summary)
    flagged = sum(r['review_clouds'] for r in summary)
    write_json(output / 'manifest.json', dict(
        scene_count=len(scenes), pair_count=len(per_cloud), review_clouds=flagged,
        normalization='(noisy[i] - clean[i]) / max_norm(clean - clean_bbox_center)',
        sigma_eff='sqrt(trace(population_covariance(delta)) / 3)',
        aggregation='equal per-cloud means; review scenes have no aggregate',
        correspondence='original row order assumed; warnings are heuristic',
        numpy_version=np.__version__, scenes=scenes, ignored=ignored))
    with ZipFile(archive, 'x', compression=ZIP_DEFLATED) as bundle:
        for name in ('summary.csv', 'per_cloud.csv', 'manifest.json'):
            bundle.write(output / name, arcname=name)
    print(f'{len(summary)} scenes, {len(per_cloud)} cloud pairs, {flagged} flagged for review')
    print(f'ZIP={archive}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_root', type=Path, default=Path('data'))
    for key in ('punet_root', 'pcnet_root', 'punet_noisy_root', 'pcnet_noisy_root', 'other_noise_root'):
        parser.add_argument('--' + key, type=Path)
    parser.add_argument('--output_root', type=Path, help='New report folder, never overwritten')
    parser.add_argument('--plan_only', action='store_true', help='Check scene and filename sets only')
    args = parser.parse_args()
    scenes, ignored = discover(args)
    print(f'Found {len(scenes)} scenes, {sum(len(s["files"]) for s in scenes)} cloud pairs, '
          f'{len(ignored)} ignored directories', flush=True)
    for scene in scenes:
        previous = 10 if scene['dataset'] == 'pcnet_gaussian' else 20
        if len(scene['files']) != previous:
            print(f'WARNING {scene["noisy_dir"]}: {len(scene["files"])} pairs, '
                  f'previous benchmark had {previous}', flush=True)
    if args.plan_only:
        for scene in scenes:
            print(f'{scene["dataset"]} {scene["points"]} {scene["noise"]:g} '
                  f'({len(scene["files"])} clouds): {scene["noisy_dir"]} -> {scene["clean_dir"]}')
        return
    run_name = f'noise_strength_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}'
    output = args.output_root or Path('experiments') / run_name
    output = output.expanduser().resolve()
    if output.exists() or (output.parent / (output.name + '.zip')).exists():
        parser.error(f'Use a new --output_root, folder or ZIP already exists: {output}')
    summary, per_cloud = audit(scenes)
    save_report(output, scenes, ignored, summary, per_cloud)


if __name__ == '__main__':
    main()
