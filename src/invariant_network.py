"""
invariant_network.py — Bonus Task: Rotation Invariant Classifier

Builds a classifier that is invariant to the discovered rotation symmetry by:
1. Canonicalising the latent vector using the best rotation generator
   (we find the canonical orientation by minimising a structural cost).
2. Classifying from the canonicalised latent.

Compares:
  A) Baseline: VAE encode → MLP classify (no canonicalisation)
  B) Invariant: VAE encode → canonicalise → MLP classify

Usage:
    python src/invariant_network.py
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(__file__))
from vae import VAE
from dataset import RotatedMNISTDataset, prepare_data
from unsupervised_symmetry import LieGenerators
from utils import set_seed, get_device

CKPT_DIR = os.path.join(os.path.dirname(__file__), "..", "checkpoints")


# ---------------------------------------------------------------------------
# Canonicalisation
# ---------------------------------------------------------------------------

@torch.no_grad()
def canonicalise(z: torch.Tensor, A: torch.Tensor,
                 n_steps: int = 36) -> torch.Tensor:
    """
    Find theta* = argmin_theta  ||z_canonical - z_ref||
    where z_canonical = exp(theta * A) @ z.

    As a proxy we pick the theta that maximises the first component
    of the transformed latent (a simple reference direction trick).
    Returns z transformed by G(theta*).
    """
    thetas = torch.linspace(0, 2 * np.pi, n_steps, device=z.device)
    best_theta = torch.zeros(z.size(0), device=z.device)
    best_val = torch.full((z.size(0),), -1e9, device=z.device)

    for theta in thetas:
        G = torch.linalg.matrix_exp(theta * A)   # (D, D)
        z_rot = z @ G.T                           # (B, D)
        val = z_rot[:, 0]                         # projection on first axis
        mask = val > best_val
        best_val[mask] = val[mask]
        best_theta[mask] = theta

    # Apply the best rotation per sample
    z_canon = torch.zeros_like(z)
    for i, theta in enumerate(best_theta):
        G = torch.linalg.matrix_exp(theta * A)
        z_canon[i] = z[i] @ G.T
    return z_canon


# ---------------------------------------------------------------------------
# Classifier MLP
# ---------------------------------------------------------------------------

class ClassifierMLP(nn.Module):
    def __init__(self, latent_dim: int = 16, n_classes: int = 2, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, z):
        return self.net(z)


# ---------------------------------------------------------------------------
# Training + evaluation helpers
# ---------------------------------------------------------------------------

def train_classifier_on_latents(z_train, y_train, z_val, y_val,
                                  latent_dim, device, epochs=30,
                                  batch_size=256, lr=1e-3, name=""):
    loader = DataLoader(TensorDataset(z_train, y_train),
                        batch_size=batch_size, shuffle=True)
    clf = ClassifierMLP(latent_dim=latent_dim).to(device)
    opt = optim.Adam(clf.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    print(f"\n  Training {name} classifier …")
    for ep in range(1, epochs + 1):
        clf.train()
        for zb, yb in loader:
            zb, yb = zb.to(device), yb.to(device)
            opt.zero_grad()
            loss = criterion(clf(zb), yb)
            loss.backward()
            opt.step()
        if ep % 10 == 0 or ep == 1:
            clf.eval()
            with torch.no_grad():
                logits = clf(z_val.to(device))
                acc = (logits.argmax(1) == y_val.to(device)).float().mean().item()
            print(f"    Epoch {ep:>3}  val acc={100*acc:.1f}%")
    return clf


@torch.no_grad()
def evaluate_under_all_rotations(vae, clf, A_rot, ds_pairs, device,
                                  canonicalise_flag: bool):
    """Accuracy over all (sample, angle) pairs."""
    clf.eval(); vae.eval()
    loader = DataLoader(ds_pairs, batch_size=512, shuffle=False)
    correct, total = 0, 0
    for img_o, img_r, angle_idx, labels in loader:
        # Use the *rotated* image as input
        mu, _ = vae.encode(img_r.to(device))
        if canonicalise_flag:
            mu = canonicalise(mu, A_rot)
        logits = clf(mu)
        preds = logits.argmax(1).cpu()
        # labels are 1 or 2; map to 0/1
        targets = labels - 1
        correct += (preds == targets).sum().item()
        total += labels.size(0)
    return correct / total


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--rotation-gen-idx", type=int, default=-1,
                        help="Which generator index is the rotation one (-1 = auto-detect)")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device()
    print(f"Device: {device}")

    # Load VAE
    vae_ckpt = os.path.join(CKPT_DIR, "vae.pt")
    ckpt = torch.load(vae_ckpt, map_location=device)
    latent_dim = ckpt.get("latent_dim", args.latent_dim)
    vae = VAE(latent_dim=latent_dim).to(device)
    vae.load_state_dict(ckpt["state_dict"])
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)

    # Load discovered generators
    gen_ckpt_path = os.path.join(CKPT_DIR, "sym_generators.pt")
    assert os.path.exists(gen_ckpt_path), \
        "Run unsupervised_symmetry.py first to obtain sym_generators.pt"
    gen_ckpt = torch.load(gen_ckpt_path, map_location=device)
    n_generators = gen_ckpt["n_generators"]
    generators = LieGenerators(latent_dim=latent_dim, n_generators=n_generators).to(device)
    generators.load_state_dict(gen_ckpt["state_dict"])
    generators.eval()
    print(f"Loaded {n_generators} generators from {gen_ckpt_path}")

    # Identify rotation generator
    gen_matrices = generators.get_generators()  # (K, D, D)
    if args.rotation_gen_idx < 0:
        # Use the first generator as proxy (or auto-detect via earlier script)
        rot_gen_idx = 0
        print(f"Auto-selecting generator {rot_gen_idx} as rotation generator.")
        print("  (Run unsupervised_symmetry.py to see the full alignment report.)")
    else:
        rot_gen_idx = args.rotation_gen_idx
    A_rot = gen_matrices[rot_gen_idx].detach()   # (D, D)

    # Encode training data (angle=0 only → clean latents)
    prepare_data()
    train_ds = RotatedMNISTDataset("train")
    print("\nEncoding angle-0 training images …")
    z_train_list, y_train_list = [], []
    with torch.no_grad():
        for img, label, angle_idx in train_ds:
            if angle_idx != 0:
                continue
            mu, _ = vae.encode(img.unsqueeze(0).to(device))
            z_train_list.append(mu.cpu()[0])
            y_train_list.append(label - 1)   # 0/1

    z_train = torch.stack(z_train_list)
    y_train = torch.tensor(y_train_list, dtype=torch.long)

    # Canonicalised training latents
    print("Canonicalising training latents …")
    z_train_canon = canonicalise(z_train.to(device), A_rot).cpu()

    # Encode test data (all angles → to test rotation robustness)
    test_pairs = RotatedMNISTDataset("test", return_pairs=True)

    # Use angle=0 test images for validation during training
    test_ds = RotatedMNISTDataset("test")
    z_val_list, y_val_list = [], []
    with torch.no_grad():
        for img, label, angle_idx in test_ds:
            if angle_idx != 0:
                continue
            mu, _ = vae.encode(img.unsqueeze(0).to(device))
            z_val_list.append(mu.cpu()[0])
            y_val_list.append(label - 1)
    z_val = torch.stack(z_val_list)
    y_val = torch.tensor(y_val_list, dtype=torch.long)
    z_val_canon = canonicalise(z_val.to(device), A_rot).cpu()

    # Train two classifiers
    clf_baseline = train_classifier_on_latents(
        z_train, y_train, z_val, y_val,
        latent_dim, device, epochs=args.epochs, name="Baseline (no canon)")

    clf_invariant = train_classifier_on_latents(
        z_train_canon, y_train, z_val_canon, y_val,
        latent_dim, device, epochs=args.epochs, name="Invariant (canonicalised)")

    # Evaluate both on all rotations of test set
    print("\n=== Evaluation on ALL rotation angles ===")
    acc_baseline = evaluate_under_all_rotations(
        vae, clf_baseline, A_rot, test_pairs, device, canonicalise_flag=False)
    acc_invariant = evaluate_under_all_rotations(
        vae, clf_invariant, A_rot, test_pairs, device, canonicalise_flag=True)

    print(f"\n  Baseline accuracy  (all rotations): {100*acc_baseline:.2f}%")
    print(f"  Invariant accuracy (all rotations): {100*acc_invariant:.2f}%")
    print(f"  Improvement: {100*(acc_invariant - acc_baseline):+.2f}%")

    # Save classifiers
    torch.save(clf_baseline.state_dict(),  os.path.join(CKPT_DIR, "clf_baseline.pt"))
    torch.save(clf_invariant.state_dict(), os.path.join(CKPT_DIR, "clf_invariant.pt"))
    print("\n=== Rotation Invariant Network complete ===")


if __name__ == "__main__":
    main()
