"""Run a deterministic synthetic Sketched RegMean/Woodbury demonstration."""

from __future__ import annotations

import torch
import torch.nn as nn

from sketched_regmean import make_projection, projected_activation_gram, sketch_regmean


def dense_reference(updates, covariances, projection, weights, diagonal_mix, ridge):
    grams = [projection @ cov @ projection.T for cov in covariances]
    mixed = [diagonal_mix * gram + (1.0 - diagonal_mix) * torch.diag(gram.diagonal())
             for gram in grams]
    system = sum(weight * gram for weight, gram in zip(weights, mixed))
    scale = system.diagonal().mean().abs().clamp_min(torch.finfo(system.dtype).eps)
    system = system + ridge * scale * torch.eye(
        system.shape[0], dtype=system.dtype, device=system.device
    )
    numerator = sum(weight * (delta @ gram)
                    for weight, delta, gram in zip(weights, updates, mixed))
    return torch.linalg.solve(system, numerator.T).T


def main() -> None:
    torch.manual_seed(2026)
    dtype = torch.float64
    input_dim, output_dim, sketch_dim = 12, 5, 4
    layer = nn.Linear(input_dim, output_dim, bias=False)
    projection_float = make_projection(layer, sketch_dim, seed=17)
    projection = projection_float.to(dtype=dtype)
    activations = [torch.randn(128, input_dim, dtype=dtype) for _ in range(3)]
    covariances = [projected_activation_gram(layer, a.float(), projection_float).to(dtype=dtype)
                   for a in activations]
    updates = [torch.randn(output_dim, input_dim, dtype=dtype) for _ in activations]
    weights = [1.0 / len(updates)] * len(updates)
    diagonal_mix, ridge = 0.9, 1e-6

    result, diagnostics = sketch_regmean(
        updates, covariances, projection, weights, diagonal_mix, ridge
    )
    reference = dense_reference(
        updates, covariances, projection, weights, diagonal_mix, ridge
    )
    absolute_error = torch.max(torch.abs(result - reference)).item()
    relative_error = (torch.linalg.norm(result - reference)
                      / torch.linalg.norm(reference).clamp_min(torch.finfo(dtype).eps)).item()

    print(f"input dimension: {input_dim}; sketch dimension: {sketch_dim}")
    print(f"solver: {diagnostics['solver']}; effective rank: {diagnostics['effective_rank']}")
    print(f"maximum absolute difference vs dense reference: {absolute_error:.3e}")
    print(f"relative Frobenius difference vs dense reference: {relative_error:.3e}")


if __name__ == "__main__":
    main()
