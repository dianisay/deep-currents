"""Synthetic test surfaces with known boundaries."""

from __future__ import annotations

import numpy as np
import trimesh


def sphere_cap(
    radius: float = 50.0,
    cap_angle_deg: float = 45.0,
    resolution: int = 32,
) -> trimesh.Trimesh:
    """Generate an open sphere cap mesh with a circular boundary.

    Parameters
    ----------
    radius : sphere radius
    cap_angle_deg : half-angle of the cap (0-90)
    resolution : number of subdivisions in polar and azimuthal directions
    """
    theta_max = np.radians(cap_angle_deg)
    n_theta = max(4, resolution // 2)
    n_phi = resolution

    thetas = np.linspace(0, theta_max, n_theta)
    phis = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)

    verts = []
    for i, th in enumerate(thetas):
        for j, ph in enumerate(phis):
            x = radius * np.sin(th) * np.cos(ph)
            y = radius * np.sin(th) * np.sin(ph)
            z = radius * np.cos(th)
            verts.append([x, y, z])
    verts = np.array(verts)

    faces = []
    for i in range(n_theta - 1):
        for j in range(n_phi):
            j_next = (j + 1) % n_phi
            v00 = i * n_phi + j
            v01 = i * n_phi + j_next
            v10 = (i + 1) * n_phi + j
            v11 = (i + 1) * n_phi + j_next
            faces.append([v00, v10, v01])
            faces.append([v01, v10, v11])
    faces = np.array(faces)

    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def add_noise(
    mesh: trimesh.Trimesh,
    sigma: float = 0.3,
) -> np.ndarray:
    """Add Gaussian noise to mesh vertices."""
    points = np.array(mesh.vertices, dtype=np.float64)
    points += np.random.randn(*points.shape) * sigma
    return points
