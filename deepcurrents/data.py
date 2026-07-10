"""Target data preparation: normalize a mesh and extract boundary + surface samples."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import torch
import trimesh
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


@dataclass
class PreparedTarget:
    """Preprocessed target surface data for training."""

    vertices: torch.Tensor
    faces: torch.Tensor
    face_normals: torch.Tensor
    boundary_verts: torch.Tensor
    boundary_edges: torch.Tensor
    surface_points: torch.Tensor
    surface_normals: torch.Tensor
    normalization_center: NDArray[np.float64]
    normalization_scale: float


def prepare_target(
    mesh: trimesh.Trimesh,
    boundary_vertices: NDArray[np.float64] | None = None,
    n_surface_samples: int = 10_000,
    device: str = "cpu",
) -> PreparedTarget:
    """Normalize a target mesh to [-0.5, 0.5]^3 and extract boundary + surface samples."""
    verts = np.array(mesh.vertices, dtype=np.float64)

    center = (verts.max(axis=0) + verts.min(axis=0)) / 2.0
    verts_centered = verts - center
    scale = np.abs(verts_centered).max() * 2.2
    verts_norm = verts_centered / scale

    logger.info(
        f"Normalized mesh to [-0.5, 0.5]^3: center={center}, scale={scale:.4f}"
    )

    if boundary_vertices is None:
        boundary_vertices = _extract_boundary(mesh)
        if boundary_vertices is not None:
            boundary_vertices = (boundary_vertices - center) / scale
            logger.info(f"Auto-extracted boundary: {len(boundary_vertices)} vertices")
        else:
            raise ValueError(
                "Mesh has no boundary edges. DeepCurrents requires an open surface "
                "with at least one boundary loop."
            )
    else:
        boundary_vertices = (boundary_vertices - center) / scale

    faces = np.array(mesh.faces, dtype=np.int64)
    mesh_norm = trimesh.Trimesh(vertices=verts_norm, faces=faces, process=False)
    face_normals = np.array(mesh_norm.face_normals, dtype=np.float64)

    surf_pts, face_idx = trimesh.sample.sample_surface(mesh_norm, n_surface_samples)
    surf_normals = face_normals[face_idx]

    bdry_edges_list = []
    bdry_v = boundary_vertices
    for i in range(len(bdry_v)):
        j = (i + 1) % len(bdry_v)
        bdry_edges_list.append(np.stack([bdry_v[i], bdry_v[j]]))
    bdry_edges = np.array(bdry_edges_list)

    return PreparedTarget(
        vertices=torch.tensor(verts_norm, dtype=torch.float32, device=device),
        faces=torch.tensor(faces, dtype=torch.long, device=device),
        face_normals=torch.tensor(face_normals, dtype=torch.float32, device=device),
        boundary_verts=torch.tensor(boundary_vertices, dtype=torch.float32, device=device),
        boundary_edges=torch.tensor(bdry_edges, dtype=torch.float32, device=device),
        surface_points=torch.tensor(surf_pts, dtype=torch.float32, device=device),
        surface_normals=torch.tensor(surf_normals, dtype=torch.float32, device=device),
        normalization_center=center,
        normalization_scale=scale,
    )


def _extract_boundary(mesh: trimesh.Trimesh) -> NDArray[np.float64] | None:
    """Extract ordered boundary loop vertices from an open mesh."""
    edge_to_faces: dict[tuple[int, int], list[int]] = {}
    for fi, face in enumerate(mesh.faces):
        for i in range(3):
            e = tuple(sorted([face[i], face[(i + 1) % 3]]))
            edge_to_faces.setdefault(e, []).append(fi)

    boundary_edges = [e for e, fl in edge_to_faces.items() if len(fl) == 1]

    if not boundary_edges:
        return None

    adj: dict[int, list[int]] = {}
    for e in boundary_edges:
        adj.setdefault(e[0], []).append(e[1])
        adj.setdefault(e[1], []).append(e[0])

    start = boundary_edges[0][0]
    ordered = [start]
    visited = {start}
    current = start
    while True:
        found_next = False
        for neighbor in adj.get(current, []):
            if neighbor not in visited:
                ordered.append(neighbor)
                visited.add(neighbor)
                current = neighbor
                found_next = True
                break
        if not found_next:
            break

    return np.array(mesh.vertices[ordered], dtype=np.float64)
