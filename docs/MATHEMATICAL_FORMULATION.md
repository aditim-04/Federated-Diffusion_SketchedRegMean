# Mathematical formulation

## Notation

For client `k` and one model layer:

- `Aₖ ∈ ℝ^(nₖ×D)` is the matrix of layer inputs (including flattened convolutional receptive-field patches).
- `Δₖ ∈ ℝ^(O×D)` is the client update in output-by-input weight layout.
- `πₖ ≥ 0` is the client aggregation weight, with `Σₖ πₖ = 1` in the usual weighted-average case.
- `Gₖ = AₖᵀAₖ/nₖ` is the full activation Gram.
- `α ∈ [0,1]` is diagonal mixing, and `λ ≥ 0` is the ridge coefficient.

The full Gram is `D × D`; storing or communicating it scales quadratically with the layer input dimension.

## Projection and covariance sketch

Given a positive requested sketch size `q`, define `q_eff=min(q,D)`. A seeded Gaussian matrix is orthogonalized with QR to obtain `R ∈ ℝ^(D×q_eff)` with `RᵀR=I`. The same seeded projection for a given layer is intended to be reused across clients. Grouped Conv2d layers use one independent projection per group.

For each client:

```text
Zₖ = AₖR
Cₖ = ZₖᵀZₖ/nₖ
G̃ₖ = RCₖRᵀ
```

Since `G̃ₖ` has rank at most `q_eff`, it approximates `Gₖ` when `q_eff<D`. It is not an exact Gram in that case. The sketch can be computed as projected activations without materializing `Gₖ`.

## Diagonal mixing and aggregation system

The implementation mixes the projected Gram with its diagonal in the original feature coordinates:

```text
Mₖ = α G̃ₖ + (1-α) diag(diag(G̃ₖ))
S  = Σₖ πₖ Mₖ + ρI
Y  = Σₖ πₖ ΔₖMₖ
SX = Y
```

The scaled ridge is:

```text
ρ = λ · max(|mean(diag(Σₖ πₖ G̃ₖ))|, machine_epsilon)
```

The source computes the ridge scale from the weighted projected-Gram diagonal. Let `d̄=Σₖπₖdiag(G̃ₖ)`. The system is represented as:

```text
B = diag((1-α)d̄ + ρ)
H = α Σₖ πₖ Cₖ
S = B + RHRᵀ
```

The positive-semidefinite `H` is eigendecomposed as `H=QΛQᵀ`; then `L=RQΛ^(1/2)` and `S=B+LLᵀ`. Tiny eigenvalues below the implementation tolerance are omitted from the factor. The right-hand side is built from the same mixed client statistics `ΔₖMₖ`.

## Woodbury solve

The Woodbury identity gives:

```text
S⁻¹Y = B⁻¹Y - B⁻¹L(I + LᵀB⁻¹L)⁻¹LᵀB⁻¹Y
```

The implementation computes the diagonal inverse operations using elementwise division and solves the Schur system `I+LᵀB⁻¹L`, whose dimension is the retained aggregate rank. Cholesky is attempted first, followed by a direct solve or least-squares fallback. A dense solve of the same `S` and `Y` is used only by tests/example as an independent oracle.

## Grouped convolution

For `groups=g`, each group has input dimension `D_group=(in_channels/g)·k_h·k_w`. The statistics and projection are group-indexed. Aggregation partitions output rows into groups, solves one `D_group` system per group, and concatenates the updates. There is no cross-group covariance because grouped convolution applies independent input-channel groups.

## Scope of the equations

The equations describe the implemented approximation. They do not establish that a chosen `q` preserves model quality, improves FID, reduces end-to-end bytes by a particular factor, or outperforms another aggregation method. Those require empirical comparisons.
