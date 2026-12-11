# Sketched RegMean

Sketched RegMean is a small PyTorch implementation of layer-wise aggregation using randomized low-rank approximations of activation Gram matrices. It explores how to approximate RegMean's aggregation system without constructing or transmitting every full dense Gram matrix. The package contains the projection/statistics primitives, diagonal-plus-low-rank aggregation, a Woodbury solver, tests, and a synthetic example. It does not include a federated training pipeline.

## Motivation

For a layer with input dimension `D`, RegMean uses activation statistics represented by a `D × D` Gram matrix. Dense Gram matrices require quadratic storage in `D`; sharing them across clients and layers can make communication and aggregation expensive. Sketched RegMean projects activations into a smaller `q`-dimensional space and uses the projected statistics to form an approximate aggregation system.

This repository validates the algebra and synthetic tensor behavior. It does not report measured communication savings, federated model quality, FID, or CIFAR-10 results.

## Problem and formulation

For client `k`, let `Δₖ ∈ ℝ^(O×D)` be the layer update, `Aₖ ∈ ℝ^(nₖ×D)` its layer input activations, and `πₖ` its aggregation weight. The full activation Gram is `Gₖ = AₖᵀAₖ/nₖ`. RegMean's weighted system has right-hand side `Y = Σₖ πₖ Δₖ Mₖ` and matrix `S = Σₖ πₖ Mₖ + ρI`, where `Mₖ` is the statistic used by aggregation and `ρ` is a ridge term. The returned update `X` solves `SX = Y`.

Sketched RegMean uses a deterministic seeded Gaussian projection orthonormalized by QR:

```text
R ∈ ℝ^(D×q_eff),      q_eff = min(q,D),      RᵀR = I
Zₖ = AₖR
Cₖ = ZₖᵀZₖ/nₖ
G̃ₖ = R Cₖ Rᵀ
```

When `q < D`, information outside the retained subspace is omitted. Thus `G̃ₖ` approximates the full Gram and the low-rank aggregation is generally not identical to full RegMean.

With diagonal mixing parameter `α`, the per-client statistic is:

```text
Mₖ = α G̃ₖ + (1-α) diag(diag(G̃ₖ))
```

The implementation performs the diagonal term in the original feature space. The aggregate system can be written as `S = B + LLᵀ`, where `B` is diagonal and includes ridge regularization; `L` factors the summed projected component. The ridge scale is the absolute mean diagonal of the weighted Gram, clamped away from zero, multiplied by the configured ridge coefficient.

## Woodbury solve

The matrix inverse lemma gives:

```text
(B + LLᵀ)⁻¹Y = B⁻¹Y - B⁻¹L(I + LᵀB⁻¹L)⁻¹LᵀB⁻¹Y
```

The code applies diagonal operations in `D` dimensions and solves the smaller Schur system. It uses Cholesky when available, with direct-solve and least-squares fallbacks, symmetrizes the Schur matrix, validates inputs, and checks that the output is finite. The algorithm does not explicitly form a dense `D × D` aggregate system.

## Supported layers

- `torch.nn.Linear`
- `torch.nn.Conv2d`, including grouped convolutions. Inputs are unfolded into receptive-field patches corresponding to flattened convolution-weight coordinates. Each group has separate statistics and a separate projection.
- Any positive `q`; it is capped at the layer input dimension. The original experiment accepted `q=16,32,64`, but this independent library does not impose those experiment-only choices.

## Installation

Requires Python 3.10 or newer and PyTorch 2.8.x. The following uses the standard PyPI PyTorch wheel; wheel availability and accelerator support depend on the host platform:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

For a CUDA or other accelerator-specific build, install the appropriate PyTorch wheel for the machine using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/) before installing the project. The code has been validated only in the CPU environment reported in `docs/VALIDATION.md`; this README does not claim cross-platform or CUDA validation.

## Usage

The following example computes projected statistics for synthetic Linear-layer inputs and aggregates three updates:

```python
import torch
import torch.nn as nn

from sketched_regmean import (
    make_projection,
    projected_activation_gram,
    sketch_regmean,
)

layer = nn.Linear(12, 5, bias=False)
projection = make_projection(layer, q=4, seed=17)
activations = [torch.randn(128, 12) for _ in range(3)]
covariances = [projected_activation_gram(layer, a, projection) for a in activations]
updates = [torch.randn(5, 12) for _ in activations]
weights = [1 / len(updates)] * len(updates)

aggregated_update, diagnostics = sketch_regmean(
    updates, covariances, projection, weights, diagonal_mix=0.9, ridge=1e-6
)
print(aggregated_update.shape, diagnostics["solver"])
```

Run the synthetic Woodbury comparison:

```bash
python examples/woodbury_demo.py
```

Run the unit tests:

```bash
python -m unittest discover -s tests -v
```

## API reference

`sketched_regmean` exports:

- `make_projection(module, q, seed, device=None, dtype=torch.float32)`: deterministic orthonormal projection; grouped Conv2d returns one projection per group.
- `projection_seed(base_seed, layer_name)`: stable layer-specific seed helper.
- `activation_gram(module, x)`: full activation Gram, useful as a reference or baseline.
- `projected_activation_gram(module, x, projection)`: projected covariance without creating a full Gram.
- `sketch_regmean(ds, covariances, projection, pi, diagonal_mix, ridge)`: returns `(update, diagnostics)` for an ungrouped layer.
- `sketch_regmean_grouped(...)`: applies the same aggregation independently to convolution groups.

Inputs to aggregation use `[out_features,D]` weight-update layout; client covariance and weight sequences must align. The diagnostics include Schur condition estimate, effective rank, solver name, fallback flag, and diagonal range.

## Validation status

The standalone suite passed 14 tests on Python 3.11.0 and PyTorch 2.8.0 CPU. The synthetic example reported maximum absolute error `1.066e-14` and relative Frobenius error `6.337e-15` against a dense PyTorch oracle for its fixed synthetic input. A separate comparison against the original SketchRM routines produced zero maximum absolute difference for tested projections, Gram statistics, and aggregation outputs on fixed CPU inputs. See [validation details](docs/VALIDATION.md).

These are numerical and synthetic implementation checks. No CIFAR-10 training, FID comparison, real-world communication measurement, or model-quality evaluation is included. See [validation details](docs/VALIDATION.md).

## Limitations and future work

For `q < D`, the sketch discards components outside the projected subspace. The effect on aggregation quality has not been measured on real activations. The package does not provide data loading, model training, network transport, privacy guarantees, or a federated orchestration system. Future work should compare against full RegMean and FedAvg using a documented dataset protocol, report approximation error and quality across seeds, and measure serialized communication payloads and runtime. No measured savings or model-quality improvement should be inferred from this implementation alone.

## Attribution

The original FedDrift implementation and all code and work predating Sketched RegMean were authored by my teammate. My contributions are the Sketched RegMean sketching approach, projection mechanisms, projected activation statistics, and associated aggregation extensions. The standalone package excludes the original FedDrift training pipeline. See [ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md) for the attribution statement.

## License

No license is included because ownership and redistribution permissions for the broader original work have not been established; resolve that decision before public release.
