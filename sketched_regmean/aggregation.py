"""Sketched RegMean aggregation using diagonal-plus-low-rank Woodbury solves."""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch


Diagnostics = dict[str, Any]


def sketch_regmean(
    ds: Sequence[torch.Tensor],
    covariances: Sequence[torch.Tensor],
    projections: torch.Tensor,
    pi: Sequence[float],
    diagonal_mix: float,
    ridge: float,
) -> tuple[torch.Tensor, Diagnostics]:
    """Aggregate client weight updates from projected activation covariances.

    ``ds[k]`` has shape ``[out_features,D]`` and ``covariances[k]`` has shape
    ``[q,q]``. The approximate client Gram is ``R C_k R.T``. Diagonal mixing
    takes place in the original D-dimensional space, and the aggregate system
    is solved in diagonal-plus-low-rank form without constructing a D-by-D
    matrix.
    """
    if not ds or len(ds) != len(covariances) or len(ds) != len(pi):
        raise ValueError("Client updates, covariances, and weights must have equal nonzero length")
    if not 0 <= diagonal_mix <= 1:
        raise ValueError("diagonal_mix must be in [0, 1]")
    if not math.isfinite(float(ridge)) or ridge < 0:
        raise ValueError("ridge must be finite and non-negative")
    if projections.ndim != 2:
        raise ValueError("sketch_regmean expects a single group projection [D,q]")
    d, q = projections.shape
    if q < 1 or d < 1:
        raise ValueError("Projection dimensions must be positive")
    if any(w.ndim != 2 or w.shape[1] != d for w in ds):
        raise ValueError("Weight updates must be [out,D] and match the projection")
    if any(c.shape != (q, q) for c in covariances):
        raise ValueError("Projected covariances must be [q,q] and match the projection")
    if not all(math.isfinite(float(p)) for p in pi):
        raise ValueError("Client weights must be finite")

    r = projections.to(dtype=ds[0].dtype, device=ds[0].device)
    cs = [
        (c.to(dtype=ds[0].dtype, device=ds[0].device)
         + c.T.to(dtype=ds[0].dtype, device=ds[0].device)) * 0.5
        for c in covariances
    ]
    if not torch.isfinite(r).all() or any(not torch.isfinite(c).all() for c in cs):
        raise ValueError("Projection and projected covariances must be finite")
    if any(not torch.isfinite(w).all() for w in ds):
        raise ValueError("Client updates must be finite")

    diagonals = [torch.einsum("dq,qr,dr->d", r, c, r).clamp_min(0) for c in cs]
    mean_diag = sum(p * dg for p, dg in zip(pi, diagonals))
    ridge_value = float(ridge) * mean_diag.mean().abs().clamp_min(torch.finfo(mean_diag.dtype).eps)
    base_diag = (1 - diagonal_mix) * mean_diag + ridge_value
    if torch.any(base_diag <= 0) or not torch.isfinite(base_diag).all():
        raise RuntimeError("SketchRM diagonal-plus-ridge base is not positive finite")

    numerator = torch.zeros_like(ds[0])
    for p, delta, cov, diag in zip(pi, ds, cs, diagonals):
        numerator.add_(((delta @ r) @ cov @ r.T), alpha=float(p) * diagonal_mix)
        numerator.add_(delta * diag, alpha=float(p) * (1 - diagonal_mix))

    h = sum(p * c for p, c in zip(pi, cs)) * diagonal_mix
    h = (h + h.T) * 0.5
    if diagonal_mix == 0:
        factor = r.new_zeros((d, 0))
    else:
        eigvals, eigvecs = torch.linalg.eigh(h)
        tol = torch.finfo(eigvals.dtype).eps * max(float(eigvals.abs().max()), 1.0) * q
        keep = eigvals > tol
        factor = r @ (eigvecs[:, keep] * eigvals[keep].clamp_min(0).sqrt().unsqueeze(0))

    rhs = numerator.T / base_diag[:, None]
    solver, fallback = "diagonal_only", False
    if factor.shape[1]:
        weighted_factor = factor / base_diag[:, None]
        small = torch.eye(factor.shape[1], dtype=r.dtype, device=r.device) + factor.T @ weighted_factor
        small_rhs = factor.T @ rhs
        small = (small + small.T) * 0.5
        condition = torch.linalg.cond(small).item()
        try:
            chol, info = torch.linalg.cholesky_ex(small)
            if int(info.max().item()) == 0:
                correction = torch.cholesky_solve(small_rhs, chol)
                solver = "woodbury_cholesky"
            else:
                correction = torch.linalg.solve(small, small_rhs)
                solver, fallback = "woodbury_direct_solve", True
        except RuntimeError:
            correction = torch.linalg.lstsq(small, small_rhs).solution
            solver, fallback = "woodbury_least_squares", True
        solved = rhs - weighted_factor @ correction
    else:
        condition = 1.0
        solved = rhs

    update = solved.T
    if not torch.isfinite(update).all():
        raise RuntimeError("SketchRM solve returned non-finite output")
    diagnostics: Diagnostics = {
        "schur_condition": condition,
        "base_diag_min": base_diag.min().item(),
        "base_diag_max": base_diag.max().item(),
        "effective_rank": int(factor.shape[1]),
        "dimension": d,
        "sketch_dimension": q,
        "solver": solver,
        "fallback": fallback,
    }
    return update, diagnostics


def sketch_regmean_grouped(
    ds: Sequence[torch.Tensor],
    covariances: Sequence[torch.Tensor],
    projections: torch.Tensor,
    pi: Sequence[float],
    diagonal_mix: float,
    ridge: float,
) -> tuple[torch.Tensor, list[Diagnostics]] | tuple[torch.Tensor, Diagnostics]:
    """Apply SketchRM independently to each convolution group."""
    if projections.ndim == 2:
        return sketch_regmean(ds, covariances, projections, pi, diagonal_mix, ridge)
    if projections.ndim != 3:
        raise ValueError("Grouped projections must have shape [groups,D,q]")
    if not ds or len(ds) != len(covariances) or len(ds) != len(pi):
        raise ValueError("Client updates, covariances, and weights must have equal nonzero length")
    groups = projections.shape[0]
    if groups < 1 or any(c.ndim != 3 or c.shape[0] != groups for c in covariances):
        raise ValueError("Grouped projected covariance shape must be [groups,q,q]")
    if any(d.ndim != 2 or d.shape[0] % groups for d in ds):
        raise ValueError("Each client update must have output rows divisible by groups")
    out_per_group = ds[0].shape[0] // groups
    if any(d.shape[0] != out_per_group * groups for d in ds):
        raise ValueError("Client updates must have matching output dimensions")

    updates: list[torch.Tensor] = []
    diagnostics: list[Diagnostics] = []
    for group in range(groups):
        client_ds = [d[group * out_per_group:(group + 1) * out_per_group] for d in ds]
        client_cs = [c[group] for c in covariances]
        update, info = sketch_regmean(
            client_ds, client_cs, projections[group], pi, diagonal_mix, ridge
        )
        updates.append(update)
        diagnostics.append(info)
    return torch.cat(updates), diagnostics
