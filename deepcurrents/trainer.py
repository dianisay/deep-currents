"""Training loop for the DeepCurrents model."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
import trimesh

from deepcurrents.config import DeepCurrentsConfig
from deepcurrents.data import PreparedTarget
from deepcurrents.metric import compute_anisotropic_metric, compute_boundary_weights
from deepcurrents.model import DeepCurrentsModel

logger = logging.getLogger(__name__)


@dataclass
class TrainingState:
    """Snapshot of training progress."""

    iteration: int = 0
    current_loss: float = 0.0
    surface_loss: float = 0.0
    total_loss: float = 0.0
    lr: float = 0.0
    elapsed_sec: float = 0.0
    losses: list[float] = field(default_factory=list)


class DeepCurrentsTrainer:
    """Trains a DeepCurrentsModel to reconstruct a target surface.

    Minimizes two losses:
    1. Current loss (mass norm): aligns j(x) with the target surface.
    2. Surface loss (hinge): forces f to jump across the target.
    """

    def __init__(
        self,
        model: DeepCurrentsModel,
        target: PreparedTarget,
        config: DeepCurrentsConfig,
    ):
        self.model = model
        self.target = target
        self.config = config
        self.optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
        self.scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer, step_size=config.lr_decay_every, gamma=config.lr_decay,
        )
        self.state = TrainingState()

        self._target_mesh_trimesh = trimesh.Trimesh(
            vertices=target.vertices.cpu().numpy(),
            faces=target.faces.cpu().numpy(),
            process=False,
        )

    def train(self, progress_callback=None) -> TrainingState:
        """Run the full training loop."""
        self.model.train()
        device = self.config.device
        t_start = time.perf_counter()

        logger.info(
            f"DeepCurrents training: {self.config.n_iterations} iterations, "
            f"lr={self.config.lr}, device={device}"
        )

        for it in range(1, self.config.n_iterations + 1):
            self.optimizer.zero_grad()

            n_u = self.config.n_samples_uniform
            n_s = self.config.n_samples_surface

            x_uniform = torch.rand(n_u, 3, device=device) * 2 - 1
            x_uniform.requires_grad_(True)

            idx = torch.randint(0, len(self.target.surface_points), (n_s,))
            x_surf = self.target.surface_points[idx]
            n_surf = self.target.surface_normals[idx]

            eps = torch.rand(n_s, 1, device=device) * (
                self.config.surface_loss_eps_max - self.config.surface_loss_eps_min
            ) + self.config.surface_loss_eps_min

            x_inside = (x_surf - eps * n_surf).detach().requires_grad_(True)
            x_outside = (x_surf + eps * n_surf).detach().requires_grad_(True)

            x_all = torch.cat([x_uniform, x_inside, x_outside], dim=0)

            out = self.model(x_all)
            current_uniform = out["current"][:n_u]

            x_uniform_np = x_uniform.detach().cpu().numpy()
            closest_pts, dists, face_idx = trimesh.proximity.closest_point(
                self._target_mesh_trimesh, x_uniform_np,
            )
            closest_normals = torch.tensor(
                self._target_mesh_trimesh.face_normals[face_idx],
                dtype=torch.float32, device=device,
            )

            is_boundary = torch.zeros(n_u, dtype=torch.bool, device=device)

            transformed = compute_anisotropic_metric(
                current_uniform, closest_normals, is_boundary,
            )

            half = n_u // 2
            weights = torch.ones(n_u, device=device)
            weights[:half] = compute_boundary_weights(
                x_uniform[:half].detach(),
                self.target.boundary_verts,
                sigma=self.config.boundary_weight_sigma,
            )

            current_loss = (transformed.norm(p=2, dim=-1) * weights).sum() / weights.sum()

            f_inside = out["f"][n_u: n_u + n_s]
            f_outside = out["f"][n_u + n_s:]
            surface_loss = F.relu(
                f_outside - f_inside + self.config.surface_loss_delta,
            ).mean()

            total_loss = current_loss + surface_loss
            total_loss.backward()
            self.optimizer.step()
            self.scheduler.step()

            self.state.iteration = it
            self.state.current_loss = current_loss.item()
            self.state.surface_loss = surface_loss.item()
            self.state.total_loss = total_loss.item()
            self.state.lr = self.scheduler.get_last_lr()[0]
            self.state.elapsed_sec = time.perf_counter() - t_start
            self.state.losses.append(total_loss.item())

            if it % self.config.log_every == 0 or it == 1:
                logger.info(
                    f"[{it:>6d}/{self.config.n_iterations}] "
                    f"loss={total_loss.item():.6f} "
                    f"(current={current_loss.item():.6f}, "
                    f"surface={surface_loss.item():.6f}) "
                    f"lr={self.state.lr:.2e} "
                    f"elapsed={self.state.elapsed_sec:.1f}s"
                )
                if progress_callback is not None:
                    progress_callback(self.state)

        logger.info(
            f"Training complete: final_loss={self.state.total_loss:.6f}, "
            f"elapsed={self.state.elapsed_sec:.1f}s"
        )
        return self.state
