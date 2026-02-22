"""
supervised_symmetry.py — Task 2: Supervised Symmetry Discovery

Learns an MLP that maps latent vectors z → z_rotated in the VAE latent space,
where the pair (image, rotated_image) is the supervision signal.

Usage:
    python src/supervised_symmetry.py [--latent-dim 16] [--epochs 30]
Outputs:
    checkpoints/supervised_sym.pt          — MLP weights
    checkpoints/supervised_sym_samples.png — decoded predictions vs targets
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from vae import VAE
from dataset import RotatedMNISTDataset, prepare_data, ANGLES
from utils import set_seed, get_device

CKPT_DIR = os.path.join(os.path.dirname(__file__), "..", "checkpoints")


# ---------------------------------------------------------------------------
# MLP: latent → latent rotation operator
# ---------------------------------------------------------------------------

class SymmetryMLP(nn.Module):
    """
    Maps (z, angle_idx) → z_rotated.
    We concatenate a one-hot angle encoding to the latent vector so that
    a single net covers all 11 non-zero rotation angles.
    """

    def __init__(self, latent_dim: int = 16, n_angles: int = 11, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + n_angles, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, latent_dim),
        )
        self.n_angles = n_angles
        self.latent_dim = latent_dim

    def forward(self, z: torch.Tensor, angle_idx: torch.Tensor) -> torch.Tensor:
        """
        z          : (B, latent_dim)
        angle_idx  : (B,)  values in [1..n_angles], 0 = identity (unused)
        Returns    : (B, latent_dim)
        """
        # angle_idx is 1-based; convert to 0-based one-hot
        one_hot = torch.zeros(z.size(0), self.n_angles, device=z.device)
        one_hot.scatter_(1, (angle_idx - 1).unsqueeze(1), 1.0)
        x = torch.cat([z, one_hot], dim=1)
        return self.net(x)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

@torch.no_grad()
def encode_pairs(vae, loader, device):
    """
    Returns (z_orig, z_rot, angle_idx) as CPU tensors
    covering the full dataset.
    """
    vae.eval()
    zs_orig, zs_rot, angles = [], [], []
    for img_orig, img_rot, angle_idx, _ in loader:
        mu_orig, _ = vae.encode(img_orig.to(device))
        mu_rot, _ = vae.encode(img_rot.to(device))
        zs_orig.append(mu_orig.cpu())
        zs_rot.append(mu_rot.cpu())
        angles.append(angle_idx)
    return (torch.cat(zs_orig), torch.cat(zs_rot), torch.cat(angles))


def train_mlp(mlp, z_orig, z_rot, angle_idx, args, device):
    optimizer = optim.Adam(mlp.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    dataset = torch.utils.data.TensorDataset(z_orig, z_rot, angle_idx)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    print(f"\n{'Epoch':>6}  {'MSE Loss':>12}")
    print("-" * 22)
    best_loss = float("inf")
    ckpt_path = os.path.join(CKPT_DIR, "supervised_sym.pt")

    for epoch in range(1, args.epochs + 1):
        mlp.train()
        epoch_loss = 0.0
        for z_o, z_r, a in loader:
            z_o, z_r, a = z_o.to(device), z_r.to(device), a.to(device)
            optimizer.zero_grad()
            z_pred = mlp(z_o, a)
            loss = nn.functional.mse_loss(z_pred, z_r)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        epoch_loss /= len(loader)
        scheduler.step()

        print(f"{epoch:>6}  {epoch_loss:>12.6f}")

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save({
                "latent_dim": args.latent_dim,
                "n_angles": 11,
                "state_dict": mlp.state_dict(),
            }, ckpt_path)

    print(f"\nBest MSE: {best_loss:.6f}  →  {ckpt_path}")
    return ckpt_path


# ---------------------------------------------------------------------------
# Evaluation visualisation
# ---------------------------------------------------------------------------

@torch.no_grad()
def visualise(vae, mlp, test_pairs_ds, device, n=8):
    vae.eval(); mlp.eval()
    os.makedirs(CKPT_DIR, exist_ok=True)

    angle_labels = ANGLES[1:]  # angles 30, 60, ..., 330

    fig, axes = plt.subplots(n, 3 * len(angle_labels) // 3, figsize=(18, n * 1.5))
    # Show: original | predicted rotation | ground-truth rotation  for first 3 angles
    show_angles = [0, 1, 2]  # angle indices (within 1-11): 30°, 60°, 90°

    # sample n images
    sample_indices = np.random.choice(len(test_pairs_ds) // 11, n, replace=False)

    for row, si in enumerate(sample_indices):
        for col, ai in enumerate(show_angles):
            # index into pair dataset: sample_i * 11 + angle_offset
            pair_idx = si * 11 + ai
            if pair_idx >= len(test_pairs_ds):
                continue
            img_o, img_r, angle_idx, _ = test_pairs_ds[pair_idx]
            img_o_t = img_o.unsqueeze(0).to(device)
            mu_o, _ = vae.encode(img_o_t)
            mu_pred = mlp(mu_o, torch.tensor([angle_idx], device=device))
            recon_pred = vae.decode(mu_pred).cpu().squeeze().numpy()
            recon_true = img_r.squeeze().numpy()
            recon_orig = img_o.squeeze().numpy()

            base_col = col * 3
            for axes_row in [axes] if n == 1 else [axes[row]]:
                axes_row[base_col].imshow(recon_orig, cmap="gray"); axes_row[base_col].set_title(f"Orig")
                axes_row[base_col + 1].imshow(recon_pred, cmap="gray"); axes_row[base_col + 1].set_title(f"Pred {angle_labels[ai]}°")
                axes_row[base_col + 2].imshow(recon_true, cmap="gray"); axes_row[base_col + 2].set_title(f"True {angle_labels[ai]}°")
            for ax in (axes[row] if n > 1 else axes):
                ax.axis("off")

    plt.suptitle("Supervised Symmetry MLP: Original → Predicted Rotation → True Rotation", fontsize=12)
    plt.tight_layout()
    path = os.path.join(CKPT_DIR, "supervised_sym_samples.png")
    plt.savefig(path, dpi=100)
    plt.close()
    print(f"Saved evaluation samples → {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device()
    print(f"Device: {device}")

    # Load VAE
    vae_ckpt = os.path.join(CKPT_DIR, "vae.pt")
    assert os.path.exists(vae_ckpt), f"VAE checkpoint not found: {vae_ckpt}. Run train_vae.py first."
    ckpt = torch.load(vae_ckpt, map_location=device)
    latent_dim = ckpt.get("latent_dim", args.latent_dim)
    vae = VAE(latent_dim=latent_dim).to(device)
    vae.load_state_dict(ckpt["state_dict"])
    vae.eval()
    print(f"Loaded VAE (latent_dim={latent_dim}) from {vae_ckpt}")

    # Dataset (pairs)
    prepare_data()
    train_pairs = RotatedMNISTDataset("train", return_pairs=True)
    test_pairs = RotatedMNISTDataset("test", return_pairs=True)
    train_loader = DataLoader(train_pairs, batch_size=256, shuffle=True, num_workers=0)
    print(f"Encoding training pairs … ({len(train_pairs)} pairs)")
    z_orig, z_rot, angle_idx = encode_pairs(vae, train_loader, device)
    print(f"  z_orig: {z_orig.shape}, z_rot: {z_rot.shape}, angles: {angle_idx.shape}")

    # MLP
    mlp = SymmetryMLP(latent_dim=latent_dim, n_angles=11, hidden=args.hidden).to(device)
    print(f"MLP parameters: {sum(p.numel() for p in mlp.parameters()):,}")

    train_mlp(mlp, z_orig, z_rot, angle_idx, args, device)

    # Visualise
    ckpt_data = torch.load(os.path.join(CKPT_DIR, "supervised_sym.pt"), map_location=device)
    mlp.load_state_dict(ckpt_data["state_dict"])
    visualise(vae, mlp, test_pairs, device)

    print("\n=== Supervised symmetry discovery complete ===")


if __name__ == "__main__":
    main()
