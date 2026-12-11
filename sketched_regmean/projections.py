"""Activation statistics and deterministic projections for Sketched RegMean.

Convolution inputs are represented as receptive-field patches in the same
flattened coordinates as Conv2d weights. Grouped convolutions keep independent
statistics for each group.
"""

from __future__ import annotations

import hashlib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

CONV_PATCH_BATCH = 16


def expected_input_dim(module: nn.Module) -> int:
    """Return the input dimension matching a layer's flattened weights."""
    if isinstance(module, nn.Linear):
        return module.in_features
    if isinstance(module, nn.Conv2d):
        return (module.in_channels // module.groups) * math.prod(module.kernel_size)
    raise TypeError(f"Unsupported layer type: {type(module).__name__}")


def conv_receptive_fields(module: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    """Unfold Conv2d inputs, respecting padding mode and string padding."""
    padding = module.padding
    if isinstance(padding, str):
        if padding == "same":
            total_h = module.dilation[0] * (module.kernel_size[0] - 1)
            total_w = module.dilation[1] * (module.kernel_size[1] - 1)
            x = F.pad(x, (total_w // 2, total_w - total_w // 2,
                          total_h // 2, total_h - total_h // 2))
        elif padding != "valid":
            raise ValueError(f"Unsupported Conv2d padding string: {padding}")
        padding = 0
    elif module.padding_mode != "zeros":
        x = F.pad(x, module._reversed_padding_repeated_twice, mode=module.padding_mode)
        padding = 0
    return F.unfold(x, module.kernel_size, module.dilation, padding, module.stride)


def activation_gram(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Return mean input Gram in the layer's flattened weight coordinates.

    Linear and ungrouped Conv2d layers return ``[D,D]``. Grouped Conv2d
    returns ``[groups,D_group,D_group]``. Batch and spatial positions are
    averaged uniformly.
    """
    x = x.detach().float()
    if isinstance(module, nn.Linear):
        a = x.reshape(-1, x.shape[-1])
        return (a.T @ a) / max(a.shape[0], 1)
    if not isinstance(module, nn.Conv2d):
        raise TypeError(f"Unsupported layer type: {type(module).__name__}")
    groups = module.groups
    dim = expected_input_dim(module)
    gram = torch.zeros((groups, dim, dim), device=x.device, dtype=x.dtype)
    count = 0
    for start in range(0, x.shape[0], CONV_PATCH_BATCH):
        patches = conv_receptive_fields(module, x[start:start + CONV_PATCH_BATCH])
        batch, total_dim, positions = patches.shape
        if total_dim != groups * dim:
            raise ValueError(f"unfold dimension {total_dim} does not match groups*D={groups * dim}")
        grouped = patches.transpose(1, 2).reshape(batch * positions, groups, dim)
        gram.add_(torch.einsum("ngd,nge->gde", grouped, grouped))
        count += batch * positions
    gram = gram / max(count, 1)
    return gram[0] if groups == 1 else gram


def projection_seed(base_seed: int, layer_name: str) -> int:
    """Derive a stable per-layer seed from a run seed and layer name."""
    digest = hashlib.sha256(layer_name.encode("utf-8")).digest()
    return (int(base_seed) + int.from_bytes(digest[:4], "little")) % (2**63 - 1)


def make_projection(
    module: nn.Module,
    q: int,
    seed: int,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Create a deterministic column-orthonormal projection, capped at D."""
    dim = expected_input_dim(module)
    q_eff = min(int(q), dim)
    if q_eff < 1:
        raise ValueError("Sketch dimension must be positive")
    groups = module.groups if isinstance(module, nn.Conv2d) else 1
    generator = torch.Generator(device=device or "cpu").manual_seed(int(seed))
    raw = torch.randn((groups, dim, q_eff), generator=generator, device=device, dtype=dtype)
    projections = []
    for group in range(groups):
        qmat, _ = torch.linalg.qr(raw[group], mode="reduced")
        projections.append(qmat)
    result = torch.stack(projections)
    return result[0] if groups == 1 else result


def projected_activation_gram(
    module: nn.Module, x: torch.Tensor, projection: torch.Tensor
) -> torch.Tensor:
    """Compute projected input covariance without constructing a D-by-D Gram."""
    x = x.detach().float()
    if isinstance(module, nn.Linear):
        a = x.reshape(-1, x.shape[-1])
        z = a @ projection
        return (z.T @ z) / max(z.shape[0], 1)
    if not isinstance(module, nn.Conv2d):
        raise TypeError(f"Unsupported layer type: {type(module).__name__}")
    groups = module.groups
    dim = expected_input_dim(module)
    q = projection.shape[-1]
    gram = torch.zeros((groups, q, q), device=x.device, dtype=x.dtype)
    count = 0
    for start in range(0, x.shape[0], CONV_PATCH_BATCH):
        patches = conv_receptive_fields(module, x[start:start + CONV_PATCH_BATCH])
        batch, _, positions = patches.shape
        grouped = patches.transpose(1, 2).reshape(batch * positions, groups, dim)
        if groups == 1:
            z = grouped[:, 0] @ projection
            gram[0].add_(z.T @ z)
        else:
            z = torch.einsum("ngd,gdq->ngq", grouped, projection)
            gram.add_(torch.einsum("ngq,ngp->gqp", z, z))
        count += batch * positions
    gram = gram / max(count, 1)
    return gram[0] if groups == 1 else gram
