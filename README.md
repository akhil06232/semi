# Semi-supervised Symmetry Discovery — MNIST

A complete implementation of Tasks 1–3 (+ Bonus) for the GSoC "Discovery of Hidden Symmetries and Conservation Laws" evaluation assignment.

---

## Project Structure

```
semi/
├── requirements.txt
├── README.md
├── data/
│   └── rotated_mnist.npz        # Auto-generated on first run
├── checkpoints/                  # Model weights + visualisations
└── src/
    ├── dataset.py                # Task 1a: Dataset preparation
    ├── vae.py                    # Task 1b: VAE model
    ├── train_vae.py              # Task 1b: VAE training
    ├── supervised_symmetry.py    # Task 2:  Supervised symmetry MLP
    ├── unsupervised_symmetry.py  # Task 3:  Unsupervised Lie algebra discovery
    ├── invariant_network.py      # Bonus:   Rotation-invariant classifier
    └── utils.py                  # Shared utilities
```

---

## Setup

```bash
pip install -r requirements.txt
```

Python ≥ 3.9 and PyTorch ≥ 2.0 are required. A CUDA GPU is recommended for Task 3 but CPU works too.

---

## Running the Tasks

Run **in order** — each task depends on checkpoints from the previous one.

### Task 1 — Dataset Preparation + VAE Training

```bash
# Step 1: download MNIST, filter to digits 1 & 2, rotate 0°..330° in 30° steps
python src/dataset.py

# Step 2: train the VAE (≈30 epochs, ~5 min on GPU / ~20 min on CPU)
python src/train_vae.py --epochs 30 --latent-dim 16
```

**Outputs:**
- `data/rotated_mnist.npz` — shape `(N, 12, 28, 28)` for train/test sets
- `checkpoints/vae.pt` — best VAE weights
- `checkpoints/vae_recon.png` — reconstruction grid (original | reconstructed pairs)
- `checkpoints/vae_latent.png` — 2D PCA scatter of latent space, coloured by digit

### Task 2 — Supervised Symmetry Discovery

```bash
python src/supervised_symmetry.py --epochs 40
```

**What it does:**
- Encodes paired `(original, rotated)` images with the frozen VAE
- Trains a conditional MLP: `z_orig + angle_one_hot → z_rotated`
- Evaluates by decoding the predicted latent and comparing to the true rotated image

**Outputs:**
- `checkpoints/supervised_sym.pt` — MLP weights
- `checkpoints/supervised_sym_samples.png` — side-by-side: original | predicted | ground truth

### Task 3 — Unsupervised Symmetry Discovery (Lie Algebra)

```bash
python src/unsupervised_symmetry.py --n-generators 4 --epochs 50
```

**What it does:**
- Learns K skew-symmetric generator matrices `{A_k}` acting on the latent space
- Loss = reconstruction preservation + **logit preservation** + generator diversity
- `exp(θ A_k) z` should leave the VAE decoder output invariant
- Checks which generator aligns best with 30° image rotation

**Outputs:**
- `checkpoints/sym_generators.pt` — discovered generator matrices
- `checkpoints/sym_orbits.png` — orbit trajectories in PCA-2D latent space
- Console: rotation-alignment report per generator

### Bonus — Rotation Invariant Network

```bash
python src/invariant_network.py
```

**What it does:**
- Uses the rotation generator from Task 3 to **canonicalise** latent vectors
- Trains two latent-space classifiers (baseline vs. canonicalised)
- Evaluates both on **all rotation angles** of the test set

**Outputs:**
- `checkpoints/clf_baseline.pt` / `checkpoints/clf_invariant.pt`
- Console: accuracy comparison (baseline vs. invariant)

---

## Full Notebook

An end-to-end walkthrough is available at:

```
notebooks/symmetry_discovery.ipynb
```

Run all cells to reproduce all tasks interactively with visualisations.

---

## Method Summary

| Task | Method |
|------|--------|
| Dataset | MNIST (digits 1 & 2), 12 rotations × 30° |
| VAE | CNN encoder/decoder, latent dim = 16, β-VAE ELBO |
| Task 2 | Conditional MLP: `(z, θ_onehot) → z_rot` |
| Task 3 | Lie algebra: learn skew-symmetric `A_k` s.t. `exp(θA_k)z` preserves logits |
| Bonus | Canonicalisation via `argmin_θ` then MLP classifier |

---

## Key References

- Dehmamy et al., *Automatic Symmetry Discovery with Lie Algebra Convolutional Network* — NeurIPS 2021
- Higgins et al., *β-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework*
- Cohen & Welling, *Group Equivariant Convolutional Networks*
