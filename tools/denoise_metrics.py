"""去噪评测共用指标；仅在实际计算时导入 PyTorch、mesh 和 CUDA 依赖。

输入为世界坐标。CD 使用干净点云单位球，P2M 使用参考 mesh 单位球；
均为双向平方距离均值之和乘 1e4，与此前 eval_saved_xyz.py 的口径一致。
两项 P2M 分别显式使用 min_triangle_area=0.0 和 0.005，不影响训练损失。
"""

import math


CONDITION_FIELDS = ['dataset', 'noise_family', 'resolution', 'noise']
METRICS = ['cd_x1e4', 'p2m_area_0_x1e4', 'p2m_area_0_005_x1e4']


def load_points(path, device):
    """读取 XYZ 的前三列，返回独立的 float32 Tensor。"""
    import numpy as np
    import torch

    points = np.loadtxt(str(path), dtype=np.float32, ndmin=2)
    if not len(points) or points.shape[1] < 3 or not np.isfinite(points[:, :3]).all():
        raise ValueError(f'Invalid XYZ coordinates: {path}')
    return torch.from_numpy(points[:, :3].copy()).to(device)


def compute_metrics(pred, clean, mesh_path, cd_metric, device):
    """计算 CD 和双 P2M，所有返回值均为有限、非负的 Python float。"""
    import numpy as np
    import torch
    import trimesh
    from utils.p2m_loss import normalize_sphere, point_mesh_bidir_distance_single_unit_sphere

    for name, points in (('prediction', pred), ('clean cloud', clean)):
        if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
                or not torch.isfinite(points).all()):
            raise ValueError(f'Invalid {name} paired with {mesh_path}')
    _, center, scale = normalize_sphere(clean.unsqueeze(0))
    if not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError(f'Degenerate clean cloud paired with {mesh_path}')
    cd = cd_metric((pred.unsqueeze(0) - center) / scale,
                   (clean.unsqueeze(0) - center) / scale).item() * 1e4

    mesh = trimesh.load(str(mesh_path))
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces) or not len(mesh.vertices):
        raise ValueError(f'Invalid triangle mesh: {mesh_path}')
    verts = torch.from_numpy(mesh.vertices.astype(np.float32)).to(device)
    faces = torch.from_numpy(mesh.faces.astype(np.int64)).to(device)
    if (verts.ndim != 2 or verts.shape[1] != 3 or not torch.isfinite(verts).all()
            or faces.ndim != 2 or faces.shape[1] != 3
            or (faces < 0).any() or (faces >= len(verts)).any()):
        raise ValueError(f'Invalid triangle mesh coordinates or indices: {mesh_path}')
    _, _, mesh_scale = normalize_sphere(verts.unsqueeze(0))
    if not torch.isfinite(mesh_scale).all() or (mesh_scale <= 0).any():
        raise ValueError(f'Degenerate triangle mesh: {mesh_path}')

    p2m_values = [
        point_mesh_bidir_distance_single_unit_sphere(
            pred, verts, faces, min_triangle_area=area).item() * 1e4
        for area in (0.0, 0.005)
    ]
    values = [cd, *p2m_values]
    if not all(math.isfinite(value) and value >= 0 for value in values):
        raise RuntimeError(f'Invalid metrics for {mesh_path}: {values}')
    return dict(zip(METRICS, values))
