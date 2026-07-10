"""Mesh extraction via marching cubes from a trained DeepCurrents model."""

from __future__ import annotations

import logging

import numpy as np
import torch
import trimesh
from skimage.measure import marching_cubes

from deepcurrents.config import DeepCurrentsConfig
from deepcurrents.data import PreparedTarget
from deepcurrents.model import DeepCurrentsModel

logger = logging.getLogger(__name__)


def extract_mesh(
    model: DeepCurrentsModel,
    target: PreparedTarget,
    config: DeepCurrentsConfig,
) -> trimesh.Trimesh:
    """Extract a triangle mesh from the learned implicit current.

    1. Compute the average value s of f on the boundary curve
    2. Run marching cubes on f(x) = s
    3. Prune vertices where |j(x)| < threshold (removes phantom surface)
    """
    model.eval()
    device = config.device
    res = config.marching_cubes_resolution

    logger.info(f"Extracting mesh: resolution={res}")

    with torch.no_grad():
        bdry_flat = target.boundary_verts.reshape(-1, 3)
        f_bdry = model.evaluate_f(bdry_flat)
        isovalue = f_bdry.mean().item()
    logger.info(f"Isovalue from boundary: {isovalue:.6f}")

    lin = torch.linspace(config.domain_min, config.domain_max, res, device=device)
    grid_x, grid_y, grid_z = torch.meshgrid(lin, lin, lin, indexing="ij")
    grid_pts = torch.stack([grid_x, grid_y, grid_z], dim=-1).reshape(-1, 3)

    f_vals = []
    batch_size = 32768
    with torch.no_grad():
        for i in range(0, len(grid_pts), batch_size):
            batch = grid_pts[i: i + batch_size]
            f_batch = model.evaluate_f(batch)
            f_vals.append(f_batch.cpu())

    f_grid = torch.cat(f_vals, dim=0).reshape(res, res, res).numpy()

    try:
        mc_verts, mc_faces, mc_normals, _ = marching_cubes(
            f_grid, level=isovalue,
            spacing=(2.0 / res, 2.0 / res, 2.0 / res),
        )
    except ValueError:
        logger.warning("Marching cubes found no surface at the computed isovalue")
        return trimesh.Trimesh()

    mc_verts = mc_verts + config.domain_min

    logger.info(
        f"Marching cubes: {len(mc_verts)} vertices, {len(mc_faces)} faces "
        f"before pruning"
    )

    mc_verts_t = torch.tensor(mc_verts, dtype=torch.float32, device=device)
    mc_verts_t.requires_grad_(True)

    current_norms = []
    with torch.enable_grad():
        for i in range(0, len(mc_verts_t), batch_size):
            batch = mc_verts_t[i: i + batch_size]
            if not batch.requires_grad:
                batch.requires_grad_(True)
            out = model(batch)
            norms = out["current"].detach().norm(p=2, dim=-1)
            current_norms.append(norms.cpu())

    current_norms = torch.cat(current_norms, dim=0).numpy()

    keep_mask = current_norms >= config.current_prune_threshold
    n_pruned = (~keep_mask).sum()
    logger.info(
        f"Pruning: removing {n_pruned}/{len(mc_verts)} vertices "
        f"with |j| < {config.current_prune_threshold}"
    )

    if keep_mask.sum() == 0:
        logger.warning("All vertices pruned. Try reducing current_prune_threshold.")
        return trimesh.Trimesh()

    old_to_new = np.full(len(mc_verts), -1, dtype=np.int64)
    new_idx = np.arange(keep_mask.sum())
    old_to_new[keep_mask] = new_idx

    new_verts = mc_verts[keep_mask]
    new_faces = []
    for face in mc_faces:
        mapped = old_to_new[face]
        if np.all(mapped >= 0):
            new_faces.append(mapped)

    if not new_faces:
        logger.warning("No valid faces after pruning.")
        return trimesh.Trimesh()

    new_faces = np.array(new_faces)

    new_verts = new_verts * target.normalization_scale + target.normalization_center

    result = trimesh.Trimesh(vertices=new_verts, faces=new_faces, process=True)
    logger.info(
        f"Final mesh: {len(result.vertices)} vertices, {len(result.faces)} faces"
    )
    return result
