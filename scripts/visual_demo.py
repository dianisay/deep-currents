"""Visual demo: train DeepCurrents on synthetic surfaces and visualize results.

Usage
-----
    python scripts/visual_demo.py              # full quality (~5 min on CPU)
    python scripts/visual_demo.py --quick      # fast preview (~1 min)
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import torch

from deepcurrents import (
    DeepCurrentsConfig,
    DeepCurrentsModel,
    deep_currents_reconstruct,
    compute_minimal_surface,
)
from deepcurrents.synthetic import sphere_cap, add_noise

logger = logging.getLogger(__name__)
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def setup():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    os.makedirs(OUT_DIR, exist_ok=True)


def fig1_reconstruction(quick: bool):
    """Train DeepCurrents on a sphere cap and show input vs. reconstruction."""
    logger.info("=== Figure 1: Surface Reconstruction ===")

    mesh = sphere_cap(radius=50.0, cap_angle_deg=45.0, resolution=32)
    noisy_pts = add_noise(mesh, sigma=0.3)

    cfg = DeepCurrentsConfig(
        n_iterations=500 if quick else 3000,
        n_samples_uniform=512 if quick else 2000,
        n_samples_surface=512 if quick else 2000,
        marching_cubes_resolution=48 if quick else 96,
        log_every=100,
        device="cpu",
    )

    result = deep_currents_reconstruct(
        points=noisy_pts,
        mesh_for_target=mesh,
        config=cfg,
    )

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), subplot_kw={"projection": "3d"})

    ax = axes[0]
    ax.scatter(*noisy_pts.T, s=1, alpha=0.3, c="steelblue")
    ax.set_title("Input Point Cloud")

    ax = axes[1]
    v = np.array(mesh.vertices)
    for face in mesh.faces:
        tri = v[face]
        tri = np.vstack([tri, tri[0]])
        ax.plot(*tri.T, "k-", lw=0.3, alpha=0.5)
    ax.set_title("Ground Truth Mesh")

    ax = axes[2]
    if len(result.mesh.vertices) > 0:
        v = np.array(result.mesh.vertices)
        for face in result.mesh.faces[:500]:
            tri = v[face]
            tri = np.vstack([tri, tri[0]])
            ax.plot(*tri.T, "r-", lw=0.3, alpha=0.5)
    ax.set_title(f"DeepCurrents ({result.num_output_vertices} verts)")

    for ax in axes:
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")

    fig.suptitle("DeepCurrents: Neural Implicit Surface Reconstruction", fontsize=14)
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "01_reconstruction.png")
    fig.savefig(path, dpi=150)
    logger.info(f"Saved {path}")
    plt.close(fig)

    return result


def fig2_training_loss(result):
    """Plot the training loss curve."""
    logger.info("=== Figure 2: Training Loss ===")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogy(result.training_state.losses)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Total Loss")
    ax.set_title("DeepCurrents Training Convergence")
    ax.grid(True, alpha=0.3)

    path = os.path.join(OUT_DIR, "02_training_loss.png")
    fig.savefig(path, dpi=150)
    logger.info(f"Saved {path}")
    plt.close(fig)


def fig3_boundary_field(quick: bool):
    """Visualize the Biot-Savart field of a circular boundary."""
    logger.info("=== Figure 3: Biot-Savart Boundary Field ===")
    from deepcurrents.biot_savart import biot_savart_3d

    t = torch.linspace(0, 2 * np.pi, 64)[:-1]
    bdry = torch.stack([
        0.4 * torch.cos(t),
        0.4 * torch.sin(t),
        torch.zeros_like(t),
    ], dim=-1)

    res = 30 if quick else 50
    lin = torch.linspace(-0.8, 0.8, res)
    gx, gy = torch.meshgrid(lin, lin, indexing="ij")
    pts = torch.stack([gx.flatten(), gy.flatten(), torch.zeros(res * res)], dim=-1)

    alpha = biot_savart_3d(pts, bdry, scale=1e-3)
    alpha_z = alpha[:, 2].reshape(res, res).numpy()

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(
        alpha_z.T, extent=[-0.8, 0.8, -0.8, 0.8],
        origin="lower", cmap="RdBu_r",
    )
    bdry_np = bdry.numpy()
    ax.plot(bdry_np[:, 0], bdry_np[:, 1], "k-", lw=2, label="Boundary")
    ax.set_title("Biot-Savart Field (z-component)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend()
    fig.colorbar(im, ax=ax, label=r"$\alpha_z$")

    path = os.path.join(OUT_DIR, "03_biot_savart_field.png")
    fig.savefig(path, dpi=150)
    logger.info(f"Saved {path}")
    plt.close(fig)


def fig4_minimal_surface(quick: bool):
    """Compute a minimal surface for a non-planar boundary."""
    logger.info("=== Figure 4: Minimal Surface (Soap Film) ===")

    t = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    boundary = np.column_stack([
        0.4 * np.cos(t),
        0.4 * np.sin(t),
        0.1 * np.sin(3 * t),
    ])

    cfg = DeepCurrentsConfig(
        lr=5e-4,
        n_iterations=2000 if quick else 10000,
        lr_decay_every=5000,
        n_samples_uniform=1024 if quick else 4096,
        marching_cubes_resolution=48 if quick else 96,
        log_every=500,
        device="cpu",
    )

    mesh = compute_minimal_surface(boundary, config=cfg)

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")

    ax.plot(*boundary.T, "k-", lw=2, label="Boundary")

    if len(mesh.vertices) > 0:
        v = np.array(mesh.vertices)
        for face in mesh.faces[:500]:
            tri = v[face]
            tri = np.vstack([tri, tri[0]])
            ax.plot(*tri.T, "b-", lw=0.3, alpha=0.4)

    ax.set_title(f"Minimal Surface ({len(mesh.vertices)} verts)")
    ax.legend()

    path = os.path.join(OUT_DIR, "04_minimal_surface.png")
    fig.savefig(path, dpi=150)
    logger.info(f"Saved {path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="DeepCurrents visual demo")
    parser.add_argument("--quick", action="store_true", help="Fast preview mode")
    args = parser.parse_args()

    setup()
    t0 = time.time()

    result = fig1_reconstruction(args.quick)
    fig2_training_loss(result)
    fig3_boundary_field(args.quick)
    fig4_minimal_surface(args.quick)

    elapsed = time.time() - t0
    logger.info(f"\nAll figures saved to {OUT_DIR}/ ({elapsed:.0f}s total)")


if __name__ == "__main__":
    main()
