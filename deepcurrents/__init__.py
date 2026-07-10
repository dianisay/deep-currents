"""DeepCurrents: Neural implicit surfaces with explicit boundary control.

Clean-room reimplementation of Palmer, Smirnov, Wang, Chern & Solomon (CVPR 2022).
No PyTorch3D dependency — runs cross-platform on CPU or GPU.
"""

from deepcurrents.model import (
    RandomFourierFeatures,
    CurrentMLP,
    DeepCurrentsModel,
)
from deepcurrents.config import DeepCurrentsConfig
from deepcurrents.biot_savart import biot_savart_3d
from deepcurrents.metric import compute_anisotropic_metric, compute_boundary_weights
from deepcurrents.data import PreparedTarget, prepare_target
from deepcurrents.trainer import DeepCurrentsTrainer, TrainingState
from deepcurrents.meshing import extract_mesh
from deepcurrents.reconstruct import (
    DeepCurrentsResult,
    deep_currents_reconstruct,
    compute_minimal_surface,
)

__all__ = [
    "RandomFourierFeatures", "CurrentMLP", "DeepCurrentsModel",
    "DeepCurrentsConfig",
    "biot_savart_3d",
    "compute_anisotropic_metric", "compute_boundary_weights",
    "PreparedTarget", "prepare_target",
    "DeepCurrentsTrainer", "TrainingState",
    "extract_mesh",
    "DeepCurrentsResult", "deep_currents_reconstruct", "compute_minimal_surface",
]
