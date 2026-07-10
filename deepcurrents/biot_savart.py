"""Biot-Savart vector field of a closed polygonal boundary.

For a closed boundary curve the field at x is:

    alpha(x) = sum_i  [t . (r1 - r0)] * (t x r0) / |t x r0|^2

where t is the unit tangent of segment i, r0 = x - v0, r1 = x - v1.
This is the "magnetic field of a current-carrying wire" analogy used
to enforce the boundary constraint d(omega) = delta_Gamma exactly.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def biot_savart_3d(
    x: torch.Tensor,
    boundary_verts: torch.Tensor,
    scale: float = 1e-3,
) -> torch.Tensor:
    """Compute the Biot-Savart vector field of a closed polygonal boundary.

    Parameters
    ----------
    x : (M, 3) query points
    boundary_verts : (L, V, 3) boundary loops (L loops, V vertices each),
                     or (V, 3) for a single loop
    scale : normalization factor

    Returns
    -------
    alpha : (M, 3) vector field
    """
    if boundary_verts.dim() == 2:
        boundary_verts = boundary_verts.unsqueeze(0)

    result = torch.zeros_like(x)

    for loop_verts in boundary_verts:
        v0 = loop_verts
        v1 = torch.roll(loop_verts, -1, dims=0)

        edges = v1 - v0
        tangents = F.normalize(edges, p=2, dim=-1)

        r0 = x.unsqueeze(1) - v0.unsqueeze(0)
        r1 = x.unsqueeze(1) - v1.unsqueeze(0)

        r0_hat = F.normalize(r0, p=2, dim=-1)
        r1_hat = F.normalize(r1, p=2, dim=-1)

        t = tangents.unsqueeze(0)

        cross = torch.cross(t.expand_as(r0), r0, dim=-1)
        perp_sq = cross.pow(2).sum(-1, keepdim=True).clamp(min=1e-10)

        dot_diff = (r1_hat * t).sum(-1, keepdim=True) - \
                   (r0_hat * t).sum(-1, keepdim=True)

        contrib = cross * dot_diff / perp_sq
        result = result + contrib.sum(dim=1)

    return result * scale
