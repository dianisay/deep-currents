"""Hyperparameters for DeepCurrents training and meshing."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class DeepCurrentsConfig:
    """All hyperparameters for DeepCurrents training and meshing."""

    rff_dim: int = 2048
    rff_sigma: float = 2.0
    hidden_dim: int = 256
    num_hidden_layers: int = 4

    lr: float = 1e-3
    lr_decay: float = 0.6
    lr_decay_every: int = 2000
    n_iterations: int = 10_000
    n_samples_uniform: int = 4000
    n_samples_surface: int = 4000

    surface_loss_delta: float = 0.01
    surface_loss_eps_min: float = 0.001
    surface_loss_eps_max: float = 0.02
    boundary_weight_sigma: float = 0.1
    biot_savart_scale: float = 1e-3

    marching_cubes_resolution: int = 128
    current_prune_threshold: float = 5e-3

    domain_min: float = -1.0
    domain_max: float = 1.0

    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    log_every: int = 500
