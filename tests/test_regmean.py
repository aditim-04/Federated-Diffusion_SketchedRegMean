import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from sketched_regmean import (
    activation_gram,
    make_projection,
    projected_activation_gram,
    projection_seed,
    sketch_regmean,
    sketch_regmean_grouped,
)


def manual_conv_gram(module, x):
    """Independent test reference using explicit Conv2d patch construction."""
    if module.padding_mode != "zeros":
        x = F.pad(x, module._reversed_padding_repeated_twice, mode=module.padding_mode)
        padding = 0
    elif isinstance(module.padding, str):
        if module.padding == "same":
            ph = module.dilation[0] * (module.kernel_size[0] - 1)
            pw = module.dilation[1] * (module.kernel_size[1] - 1)
            x = F.pad(x, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2))
        padding = 0
    else:
        padding = module.padding
    patches = F.unfold(x, module.kernel_size, module.dilation, padding, module.stride)
    grouped = patches.transpose(1, 2).reshape(-1, module.groups,
                                               module.in_channels // module.groups
                                               * module.kernel_size[0] * module.kernel_size[1])
    result = torch.einsum("ngd,nge->gde", grouped, grouped) / grouped.shape[0]
    return result[0] if module.groups == 1 else result


def dense_sketch_reference(ds, covariances, projection, weights, mix, ridge):
    """Solve the explicit dense system implied by the SketchRM approximation."""
    grams = [projection @ c @ projection.T for c in covariances]
    mixed = [mix * g + (1.0 - mix) * torch.diag(g.diagonal()) for g in grams]
    system = sum(p * g for p, g in zip(weights, mixed))
    scale = system.diagonal().mean().abs().clamp_min(torch.finfo(system.dtype).eps)
    system = system + float(ridge) * scale * torch.eye(
        system.shape[0], dtype=system.dtype, device=system.device
    )
    numerator = sum(p * (delta @ gram) for p, delta, gram in zip(weights, ds, mixed))
    return torch.linalg.solve(system, numerator.T).T


class GramTests(unittest.TestCase):
    def test_linear_gram(self):
        layer = nn.Linear(7, 4, bias=False)
        x = torch.randn(3, 5, 7)
        flat = x.reshape(-1, 7)
        torch.testing.assert_close(activation_gram(layer, x), flat.T @ flat / len(flat))

    def test_conv_1x1(self):
        layer = nn.Conv2d(3, 5, 1)
        x = torch.randn(2, 3, 7, 6)
        torch.testing.assert_close(activation_gram(layer, x), manual_conv_gram(layer, x))

    def test_conv_3x3_padding_stride_dilation(self):
        layer = nn.Conv2d(3, 4, 3, padding=2, stride=2, dilation=2)
        x = torch.randn(2, 3, 9, 8)
        torch.testing.assert_close(activation_gram(layer, x), manual_conv_gram(layer, x))

    def test_grouped_conv_gram(self):
        layer = nn.Conv2d(4, 8, 3, padding=1, groups=2)
        x = torch.randn(2, 4, 5, 6)
        actual = activation_gram(layer, x)
        self.assertEqual(actual.shape, (2, 18, 18))
        torch.testing.assert_close(actual, manual_conv_gram(layer, x))

    def test_nonzero_and_same_padding(self):
        x = torch.randn(2, 2, 7, 8)
        for layer in (nn.Conv2d(2, 3, 3, padding=1, padding_mode="reflect"),
                      nn.Conv2d(2, 3, 3, padding="same")):
            torch.testing.assert_close(activation_gram(layer, x), manual_conv_gram(layer, x))


class ProjectionTests(unittest.TestCase):
    def test_projection_is_deterministic_orthonormal_and_dimension_capped(self):
        layer = nn.Linear(6, 2, bias=False)
        p1 = make_projection(layer, q=99, seed=42, dtype=torch.float64)
        p2 = make_projection(layer, q=99, seed=42, dtype=torch.float64)
        self.assertEqual(p1.shape, (6, 6))
        torch.testing.assert_close(p1, p2)
        torch.testing.assert_close(p1.T @ p1, torch.eye(6, dtype=torch.float64), atol=1e-12, rtol=1e-12)

    def test_layer_projection_seed_is_stable_and_distinct(self):
        self.assertEqual(projection_seed(13, "block.0"), projection_seed(13, "block.0"))
        self.assertNotEqual(projection_seed(13, "block.0"), projection_seed(13, "block.1"))

    def test_projected_linear_gram_matches_direct_projection(self):
        layer = nn.Linear(9, 4, bias=False)
        x = torch.randn(4, 5, 9)
        r = make_projection(layer, 3, 18)
        a = x.reshape(-1, 9)
        z = a @ r
        torch.testing.assert_close(projected_activation_gram(layer, x, r), z.T @ z / len(z))

    def test_projected_grouped_conv_matches_per_group_reference(self):
        layer = nn.Conv2d(4, 6, 3, padding=1, groups=2)
        x = torch.randn(2, 4, 5, 6)
        r = make_projection(layer, 4, 7)
        actual = projected_activation_gram(layer, x, r)
        full = manual_conv_gram(layer, x)
        expected = torch.stack([r[g].T @ full[g] @ r[g] for g in range(layer.groups)])
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)


class AggregationTests(unittest.TestCase):
    def test_woodbury_matches_independent_dense_approximated_system(self):
        torch.manual_seed(23)
        d, q = 9, 5
        projection = torch.linalg.qr(torch.randn(d, q, dtype=torch.float64), mode="reduced").Q
        covariances = []
        updates = []
        for _ in range(3):
            z = torch.randn(30, q, dtype=torch.float64)
            covariances.append(z.T @ z / len(z))
            updates.append(torch.randn(4, d, dtype=torch.float64))
        weights, mix, ridge = [0.2, 0.3, 0.5], 0.83, 1e-5
        actual, diagnostics = sketch_regmean(updates, covariances, projection, weights, mix, ridge)
        expected = dense_sketch_reference(updates, covariances, projection, weights, mix, ridge)
        torch.testing.assert_close(actual, expected, rtol=2e-10, atol=2e-11)
        self.assertEqual(diagnostics["solver"], "woodbury_cholesky")
        self.assertEqual(diagnostics["effective_rank"], q)

    def test_full_rank_projection_matches_dense_sketch_objective(self):
        torch.manual_seed(29)
        d = 6
        layer = nn.Linear(d, 2, bias=False)
        projection = make_projection(layer, d, 9, dtype=torch.float64)
        updates, covariances = [], []
        for _ in range(2):
            a = torch.randn(14, d, dtype=torch.float64)
            z = a @ projection
            covariances.append(z.T @ z / len(a))
            updates.append(torch.randn(2, d, dtype=torch.float64))
        weights, mix, ridge = [0.4, 0.6], 0.9, 1e-6
        actual, _ = sketch_regmean(updates, covariances, projection, weights, mix, ridge)
        expected = dense_sketch_reference(updates, covariances, projection, weights, mix, ridge)
        torch.testing.assert_close(actual, expected, rtol=2e-10, atol=2e-11)

    def test_grouped_sketch_matches_independent_group_dense_solves(self):
        torch.manual_seed(31)
        groups, d, out, q = 2, 5, 6, 3
        layer = nn.Conv2d(2 * d, out, 1, groups=groups, bias=False)
        projections = make_projection(layer, q, 8, dtype=torch.float64)
        updates, covariances = [], []
        for _ in range(2):
            per_group = []
            for group in range(groups):
                a = torch.randn(12, d, dtype=torch.float64)
                z = a @ projections[group]
                per_group.append(z.T @ z / len(a))
            covariances.append(torch.stack(per_group))
            updates.append(torch.randn(out, d, dtype=torch.float64))
        weights, mix, ridge = [0.5, 0.5], 0.9, 1e-6
        actual, diagnostics = sketch_regmean_grouped(
            updates, covariances, projections, weights, mix, ridge
        )
        out_per_group = out // groups
        expected_parts = []
        for group in range(groups):
            ds = [u[group * out_per_group:(group + 1) * out_per_group] for u in updates]
            cs = [c[group] for c in covariances]
            expected_parts.append(dense_sketch_reference(ds, cs, projections[group], weights, mix, ridge))
        torch.testing.assert_close(actual, torch.cat(expected_parts), rtol=2e-10, atol=2e-11)
        self.assertEqual(len(diagnostics), groups)

    def test_dimension_and_weight_validation(self):
        d, q = 4, 2
        r = torch.randn(d, q)
        c = torch.eye(q)
        with self.assertRaises(ValueError):
            sketch_regmean([torch.randn(2, d)], [c], r, [], 0.9, 1e-5)
        with self.assertRaises(ValueError):
            sketch_regmean([torch.randn(2, d + 1)], [c], r, [1.0], 0.9, 1e-5)
        with self.assertRaises(ValueError):
            sketch_regmean([torch.randn(2, d)], [torch.eye(q + 1)], r, [1.0], 0.9, 1e-5)

    def test_stability_and_nonfinite_input_checks(self):
        d, q = 3, 2
        r = torch.linalg.qr(torch.randn(d, q, dtype=torch.float64), mode="reduced").Q
        c = torch.diag(torch.tensor([1.0, 1e-10], dtype=torch.float64))
        update, info = sketch_regmean(
            [torch.ones(2, d, dtype=torch.float64)], [c], r, [1.0], 0.9, 1e-8
        )
        self.assertTrue(torch.isfinite(update).all())
        self.assertTrue(torch.isfinite(torch.tensor(info["schur_condition"])))
        with self.assertRaises(ValueError):
            sketch_regmean([torch.full((2, d), float("nan"))], [c], r, [1.0], 0.9, 1e-8)
        with self.assertRaises(ValueError):
            sketch_regmean([torch.ones(2, d)], [c], r, [1.0], 0.9, -1.0)


if __name__ == "__main__":
    unittest.main()
