"""Neural network components: Random Fourier Features and the current MLP."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from deepcurrents.config import DeepCurrentsConfig
from deepcurrents.biot_savart import biot_savart_3d


class RandomFourierFeatures(nn.Module):
    """Map 3-D coordinates to high-dimensional features via RFF (Tancik et al. 2020).

    gamma(x) = [sin(2*pi*B*x), cos(2*pi*B*x)]   where B ~ N(0, sigma^2)
    """

    def __init__(self, d_in: int = 3, d_out: int = 2048, sigma: float = 2.0):
        super().__init__()
        self.register_buffer("B", torch.randn(d_out // 2, d_in) * sigma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projection = (2.0 * np.pi * x) @ self.B.T
        return torch.cat([torch.sin(projection), torch.cos(projection)], dim=-1)


class CurrentMLP(nn.Module):
    """MLP mapping RFF features to a scalar field f(x).

    Softplus activations (NOT ReLU) are critical: ReLU's zero second derivative
    blurs the learned current (see ablation in Palmer et al.).
    """

    def __init__(self, d_in: int = 2048, hidden_dim: int = 256, num_layers: int = 4):
        super().__init__()
        layers: list[nn.Module] = []
        layers.append(nn.Linear(d_in, hidden_dim))
        layers.append(nn.Softplus())
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.Softplus())
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class DeepCurrentsModel(nn.Module):
    """Neural implicit surface with explicit boundary via the theory of currents.

    The current j(x) = grad f(x) + alpha(x) represents the surface normal
    direction; the surface is where |j| concentrates.
    """

    def __init__(self, config: DeepCurrentsConfig, boundary_verts: torch.Tensor):
        super().__init__()
        self.config = config
        self.rff = RandomFourierFeatures(
            d_in=3, d_out=config.rff_dim, sigma=config.rff_sigma,
        )
        self.mlp = CurrentMLP(
            d_in=config.rff_dim, hidden_dim=config.hidden_dim,
            num_layers=config.num_hidden_layers,
        )
        self.register_buffer("boundary_verts", boundary_verts)

    def forward(
        self, x: torch.Tensor, return_components: bool = False,
    ) -> dict[str, torch.Tensor]:
        x_clamped = x.clamp(self.config.domain_min, self.config.domain_max)
        features = self.rff(x_clamped)
        f = self.mlp(features)

        df = torch.autograd.grad(
            outputs=f, inputs=x,
            grad_outputs=torch.ones_like(f),
            create_graph=True, retain_graph=True,
        )[0]

        alpha = biot_savart_3d(
            x_clamped, self.boundary_verts, scale=self.config.biot_savart_scale,
        )

        current = df + alpha
        out: dict[str, torch.Tensor] = {"f": f, "current": current}
        if return_components:
            out["df"] = df
            out["alpha"] = alpha
        return out

    def evaluate_f(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate only the scalar field f (no gradient computation)."""
        x_clamped = x.clamp(self.config.domain_min, self.config.domain_max)
        features = self.rff(x_clamped)
        return self.mlp(features)
