# SketchRM
### Communication-Efficient RegMean for Federated Diffusion Models

SketchRM is a communication-efficient model aggregation approach for federated learning that combines randomized Gram-matrix sketching with timestep-selective RegMean aggregation and trust-bounded updates.

Designed for heterogeneous federated diffusion training, SketchRM addresses two major limitations of conventional RegMean: high communication overhead and unstable parameter updates.

### Key Components
- **Randomized Gram-Matrix Sketching:** Compresses client-side Gram matrices into compact 32 × 32 sketches while retaining exact diagonal information.
- **Woodbury-Based Aggregation:** Uses the Woodbury matrix identity for efficient server-side matrix computations.
- **Timestep-Selective Aggregation:** Applies RegMean to low-noise diffusion timesteps (t < 400), retaining FedAvg for other timestep bands.
- **FedAvg Warm-up:** Uses 20 rounds of FedAvg before activating SketchRM.
- **Trust-Bounded Updates:** Caps aggregation corrections to maintain model-weight stability.

### Experimental Results

Evaluated at communication Round 50 on CIFAR-10 with 10 heterogeneous clients (one class per client):

| Metric | Result |
|---|---:|
| Communication per client per round | 1.45 MB |
| Full RegMean communication | 1,820.33 MB |
| Communication reduction | 1,252× |
| Total gradient drift reduction vs FedAvg | 16.5% |
| Low-noise drift reduction (t < 400) | 21.7% |
| Weight norm difference vs FedAvg | +0.4% |

### Tech Stack
Python · PyTorch · Federated Learning · Randomized Linear Algebra

*Note: Reported results are from Round 50 experiments. Image-quality evaluation using FID remains ongoing.*