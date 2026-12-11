# Validation

Validation results are divided into three categories to avoid treating algebraic checks as empirical federated-learning evidence.

## 1. Numerical equivalence tests

`tests/test_regmean.py` checks:

- Deterministic projection generation and column orthogonality.
- Linear activation Gram calculations.
- Conv2d receptive-field statistics, including grouped, strided, dilated, nonzero-padding, and `same` padding cases.
- Projected Linear and grouped-convolution statistics against direct calculations.
- Woodbury aggregation against an independently assembled dense system using the same projected-Gram approximation.
- Full-rank projected aggregation against the corresponding dense approximate objective.
- Invalid dimensions, non-finite updates, and ridge validation.

These comparisons validate numerical implementation of the stated system. They do not compare to a complete federated training baseline.

## 2. Synthetic implementation validation

`examples/woodbury_demo.py` creates deterministic synthetic activations, computes projected covariances, aggregates synthetic updates, and prints absolute and relative differences against a dense PyTorch solve. It requires only PyTorch and the standard library.

The original project also had synthetic smoke scripts for its UNet training pipeline. Those depend on FedDrift model/training modules and are deliberately not included in this standalone package. This repository's demonstration focuses on the aggregation calculation itself.

## 3. Empirical federated-learning evaluation

No CIFAR-10 training or evaluation is included. No FID values, model-quality improvements, measured communication reduction, runtime advantage, or memory advantage are claimed. Full RegMean/FedAvg comparisons, real activation approximation error, payload measurements, multiple seeds, and quality metrics remain future work.

## Reproduce checks

From the repository root with the documented PyTorch environment:

```bash
python -m unittest discover -s tests -v
python examples/woodbury_demo.py
python -m compileall -q sketched_regmean tests examples
```

## Results recorded for this extraction

On Python 3.11.0 with PyTorch 2.8.0 CPU:

- The standalone suite passed all 14 tests.
- The demo selected the Cholesky Woodbury path and reported maximum absolute difference `1.066e-14` and relative Frobenius difference `6.337e-15` versus its independent dense solve.
- A separate synthetic compatibility check compared projection seeds, projection matrices, Linear and grouped Conv2d statistics, and Linear/grouped aggregation against the original SketchRM implementation. The measured maximum absolute differences were zero for each compared output on those fixed CPU inputs.
- `compileall` and import from outside the repository root passed. An editable package build/install was tested in a repository-local virtual environment reusing the available system PyTorch.

These are implementation-level CPU results for the tested inputs and versions. They do not establish compatibility across other PyTorch versions, platforms, devices, models, or federated-learning workloads.
