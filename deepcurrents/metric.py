"""Anisotropic metric and boundary weighting for the current loss."""

from __future__ import annotations

import torch


def compute_anisotropic_metric(
    current: torch.Tensor,
    closest_normals: torch.Tensor,
    is_boundary: torch.Tensor,
) -> torch.Tensor:
    """Apply the data-dependent metric B_x to the current vector.

    B_x = (I - n*n^T) for interior points (penalizes deviation from target normal)
    B_x = I            for boundary-adjacent points (no penalty near boundary)
    """
    n_dot_v = (closest_normals * current).sum(dim=-1, keepdim=True)
    normal_component = closest_normals * n_dot_v

    transformed = current.clone()
    interior_mask = ~is_boundary
    transformed[interior_mask] = current[interior_mask] - normal_component[interior_mask]

    return transformed


def compute_boundary_weights(
    points: torch.Tensor,
    boundary_verts: torch.Tensor,
    sigma: float = 0.1,
) -> torch.Tensor:
    """Gaussian boundary weighting: w(x) = exp(-dist^2 / (2*sigma^2)).

    Points closer to the boundary receive higher weight in the current loss,
    sharpening the reconstruction near the prescribed boundary.
    """
    if boundary_verts.dim() == 2:
        boundary_verts = boundary_verts.unsqueeze(0)

    min_dist_sq = torch.full((points.shape[0],), float("inf"), device=points.device)

    for loop_verts in boundary_verts:
        v0 = loop_verts
        v1 = torch.roll(loop_verts, -1, dims=0)
        edges = v1 - v0
        edge_len_sq = edges.pow(2).sum(-1).clamp(min=1e-12)

        diff = points.unsqueeze(1) - v0.unsqueeze(0)
        t = (diff * edges.unsqueeze(0)).sum(-1) / edge_len_sq.unsqueeze(0)
        t = t.clamp(0.0, 1.0)

        closest = v0.unsqueeze(0) + t.unsqueeze(-1) * edges.unsqueeze(0)
        dist_sq = (points.unsqueeze(1) - closest).pow(2).sum(-1)
        min_per_loop = dist_sq.min(dim=1).values
        min_dist_sq = torch.min(min_dist_sq, min_per_loop)

    return torch.exp(-min_dist_sq / (2.0 * sigma ** 2))
