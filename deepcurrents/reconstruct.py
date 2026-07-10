"""High-level API: full reconstruction and minimal surface computation."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np
import torch
import trimesh
from numpy.typing import NDArray

from deepcurrents.config import DeepCurrentsConfig
from deepcurrents.data import PreparedTarget, prepare_target
from deepcurrents.meshing import extract_mesh
from deepcurrents.model import DeepCurrentsModel
from deepcurrents.trainer import DeepCurrentsTrainer, TrainingState

logger = logging.getLogger(__name__)


@dataclass
class DeepCurrentsResult:
    """Result container for surface reconstruction."""

    mesh: trimesh.Trimesh
    training_state: TrainingState
    elapsed_ms: float
    num_input_points: int
    num_output_vertices: int
    config: DeepCurrentsConfig


def deep_currents_reconstruct(
    points: NDArray[np.float64],
    normals: NDArray[np.float64] | None = None,
    boundary_vertices: NDArray[np.float64] | None = None,
    mesh_for_target: trimesh.Trimesh | None = None,
    config: DeepCurrentsConfig | None = None,
    progress_callback=None,
) -> DeepCurrentsResult:
    """Reconstruct a surface with explicit boundary using DeepCurrents.

    Parameters
    ----------
    points : (N, 3) input point cloud
    normals : (N, 3) point normals
    boundary_vertices : (V, 3) ordered boundary loop
    mesh_for_target : target mesh for the metric
    config : hyperparameters
    progress_callback : optional callable(TrainingState)
    """
    t0 = time.perf_counter()

    if config is None:
        config = DeepCurrentsConfig()

    logger.info(
        f"DeepCurrents reconstruction: {len(points)} input points, "
        f"device={config.device}"
    )

    if mesh_for_target is None:
        raise ValueError(
            "mesh_for_target is required. Pass a trimesh.Trimesh with the target geometry."
        )

    target = prepare_target(
        mesh_for_target,
        boundary_vertices=boundary_vertices,
        n_surface_samples=max(config.n_samples_surface * 5, 20_000),
        device=config.device,
    )

    model = DeepCurrentsModel(config, target.boundary_verts).to(config.device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model parameters: {n_params:,}")

    trainer = DeepCurrentsTrainer(model, target, config)
    state = trainer.train(progress_callback=progress_callback)

    result_mesh = extract_mesh(model, target, config)

    elapsed_ms = (time.perf_counter() - t0) * 1000
    logger.info(
        f"DeepCurrents complete: {len(result_mesh.vertices)} vertices, "
        f"elapsed={elapsed_ms:.0f} ms"
    )

    return DeepCurrentsResult(
        mesh=result_mesh,
        training_state=state,
        elapsed_ms=elapsed_ms,
        num_input_points=len(points),
        num_output_vertices=len(result_mesh.vertices),
        config=config,
    )


def compute_minimal_surface(
    boundary_verts: NDArray[np.float64],
    config: DeepCurrentsConfig | None = None,
    progress_callback=None,
) -> trimesh.Trimesh:
    """Compute the minimal surface (soap film) spanning a boundary curve.

    This is the pure Plateau problem: minimize mass norm under Euclidean metric.
    """
    if config is None:
        config = DeepCurrentsConfig(
            lr=5e-4,
            n_iterations=50_000,
            lr_decay_every=10_000,
            n_samples_uniform=4096,
        )

    device = config.device

    center = (boundary_verts.max(0) + boundary_verts.min(0)) / 2.0
    scale = np.abs(boundary_verts - center).max() * 2.2
    bdry_norm = (boundary_verts - center) / scale
    bdry_t = torch.tensor(bdry_norm, dtype=torch.float32, device=device)

    model = DeepCurrentsModel(config, bdry_t).to(device)
    model.train()

    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=config.lr_decay_every, gamma=config.lr_decay,
    )

    logger.info(
        f"Minimal surface: {config.n_iterations} iterations, "
        f"boundary={len(boundary_verts)} vertices"
    )

    state = TrainingState()
    t_start = time.perf_counter()

    for it in range(1, config.n_iterations + 1):
        optimizer.zero_grad()

        x = torch.rand(config.n_samples_uniform, 3, device=device) * 2 - 1
        x.requires_grad_(True)

        out = model(x)
        loss = out["current"].norm(p=2, dim=-1).mean()
        loss.backward()
        optimizer.step()
        scheduler.step()

        state.iteration = it
        state.total_loss = loss.item()
        state.elapsed_sec = time.perf_counter() - t_start

        if it % config.log_every == 0 or it == 1:
            logger.info(
                f"[{it:>6d}/{config.n_iterations}] mass_norm={loss.item():.6f} "
                f"lr={scheduler.get_last_lr()[0]:.2e}"
            )
            if progress_callback is not None:
                progress_callback(state)

    target_dummy = PreparedTarget(
        vertices=bdry_t.unsqueeze(0),
        faces=torch.zeros(0, 3, dtype=torch.long, device=device),
        face_normals=torch.zeros(0, 3, device=device),
        boundary_verts=bdry_t,
        boundary_edges=torch.zeros(0, 2, 3, device=device),
        surface_points=torch.zeros(0, 3, device=device),
        surface_normals=torch.zeros(0, 3, device=device),
        normalization_center=center,
        normalization_scale=scale,
    )

    mesh = extract_mesh(model, target_dummy, config)
    logger.info(f"Minimal surface: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")
    return mesh
