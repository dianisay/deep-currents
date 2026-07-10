# DeepCurrents

Clean-room reimplementation of **Palmer, Smirnov, Wang, Chern & Solomon** (CVPR 2022):
*"DeepCurrents: Learning Implicit Representations of Shapes with Boundaries"*

This package provides a standalone, cross-platform implementation of DeepCurrents
for neural implicit surface reconstruction with explicit boundary control.
No PyTorch3D or CUDA compilation required.

## Why DeepCurrents?

Standard implicit methods (Poisson, SDFs) produce **closed** surfaces and cannot
enforce that the reconstruction ends at a prescribed boundary. DeepCurrents uses
geometric measure theory to represent surfaces as 2-currents:

```
j(x) = grad f_theta(x) + alpha_Gamma(x)
```

where `f_theta` is a neural network and `alpha_Gamma` is the Biot-Savart field
of the boundary curve. The result is an **open surface** whose boundary matches
the input curve exactly.

**Applications:** wound surface reconstruction for robotic bioprinting, where
the wound contour must be preserved as the surface boundary for toolpath planning.

## Installation

```bash
git clone https://github.com/dianisay/deep-currents.git
cd deep-currents
pip install -e .
```

**Requirements:** Python 3.10+, PyTorch 2.0+. No CUDA required.

## Quick Start

```python
import numpy as np
from deepcurrents import deep_currents_reconstruct, DeepCurrentsConfig
from deepcurrents.synthetic import sphere_cap

mesh = sphere_cap(radius=50.0, cap_angle_deg=45.0, resolution=32)
points = np.array(mesh.vertices, dtype=np.float64)

result = deep_currents_reconstruct(
    points=points,
    mesh_for_target=mesh,
    config=DeepCurrentsConfig(n_iterations=5000, device="cpu"),
)

print(f"Reconstructed: {result.num_output_vertices} vertices")
result.mesh.export("reconstructed.ply")
```

### Minimal Surface (Soap Film)

```python
from deepcurrents import compute_minimal_surface

t = np.linspace(0, 2*np.pi, 60, endpoint=False)
boundary = np.column_stack([
    0.4 * np.cos(t),
    0.4 * np.sin(t),
    0.1 * np.sin(3 * t),
])

mesh = compute_minimal_surface(boundary)
mesh.export("soap_film.ply")
```

## Visual Demo

```bash
# Quick preview (~1 min on CPU)
python scripts/visual_demo.py --quick

# Full quality (~5 min on CPU)
python scripts/visual_demo.py
```

Generates four figures in `results/`:

| File | Description |
|------|-------------|
| `01_reconstruction.png` | Input point cloud vs. ground truth vs. DeepCurrents output |
| `02_training_loss.png` | Training convergence curve |
| `03_biot_savart_field.png` | Biot-Savart vector field of a circular boundary |
| `04_minimal_surface.png` | Minimal surface (soap film) for a wavy boundary |

## Architecture

```
Input: query point x in R^3
         |
    [Random Fourier Features]    gamma(x) = [sin(2*pi*B*x), cos(2*pi*B*x)]
         |
    [MLP f_theta]                4 hidden layers x 256, Softplus
         |
    [Autograd]                   df = grad_x f(x)
         |          +--- [Biot-Savart alpha(x)] ---+
         |          |                              |
    [Current: j = df + alpha]
         |
    [Anisotropic Metric B_x]     B_x = I - n*n^T
         |
    [Mass Norm Loss]             |B_x * j(x)|
```

Key design choices (from the ablation study):

| Choice | Why |
|--------|-----|
| **Softplus** (not ReLU) | ReLU has zero second derivative, which blurs the current |
| **Random Fourier Features** | Without them, the MLP cannot learn high-frequency detail |
| **Surface loss** | The metric alone is insufficient for convergence |

## Tests

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

## Project Structure

```
deep-currents/
  deepcurrents/
    __init__.py          # Public API
    config.py            # DeepCurrentsConfig dataclass
    model.py             # RFF + MLP + DeepCurrentsModel
    biot_savart.py       # Biot-Savart vector field
    metric.py            # Anisotropic metric + boundary weights
    data.py              # Target preparation + boundary extraction
    trainer.py           # Training loop
    meshing.py           # Marching cubes mesh extraction
    reconstruct.py       # High-level API
    synthetic.py         # Test surfaces (sphere cap, etc.)
  scripts/
    visual_demo.py       # Generate demo figures
  tests/
    test_deep_currents.py
  results/               # Output directory for figures
```

## Reference

```bibtex
@inproceedings{palmer2022deepcurrents,
    title     = {DeepCurrents: Learning Implicit Representations of
                 Shapes with Boundaries},
    author    = {Palmer, David and Smirnov, Dmitriy and Wang, Stephanie
                 and Chern, Albert and Solomon, Justin},
    booktitle = {CVPR},
    year      = {2022},
    pages     = {18665--18675},
}
```

Original implementation: [github.com/dmsm/DeepCurrents](https://github.com/dmsm/DeepCurrents)

## License

MIT
