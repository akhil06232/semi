"""
train_vae.py — Task 1: Train the VAE on Rotated MNIST
Usage:
    python src/train_vae.py [--epochs 30] [--latent-dim 16] [--beta 1.0] [--batch-size 128]
Outputs:
    checkpoints/vae.pt          — best VAE weights
    checkpoints/vae_recon.png   — reconstruction grid
    checkpoints/vae_latent.png  — 2D PCA of latent space
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(__file__))
from vae import VAE
from dataset import RotatedMNISTDataset, prepare_data
from utils import set_seed, get_device, save_image_grid, plot_latent_space

CKPT_DIR = os.path.join(os.path.dirname(__file__), "..", "checkpoints")


def train_one_epoch(model, loader, optimizer, device, beta):
    model.train()
    total, recon_sum, kl_sum = 0.0, 0.0, 0.0
    for imgs, _, _ in loader:
        imgs = imgs.to(device)
        optimizer.zero_grad()
        x_recon, mu, logvar = model(imgs)
        loss, recon, kl = VAE.loss(imgs, x_recon, mu, logvar, beta=beta)
        loss.backward()
        optimizer.step()
        total += loss.item()
        recon_sum += recon.item()
        kl_sum += kl.item()
    n = len(loader)
    return total / n, recon_sum / n, kl_sum / n


@torch.no_grad()
def evaluate(model, loader, device, beta):
    model.eval()
    total, recon_sum, kl_sum = 0.0, 0.0, 0.0
    for imgs, _, _ in loader:
        imgs = imgs.to(device)
        x_recon, mu, logvar = model(imgs)
        loss, recon, kl = VAE.loss(imgs, x_recon, mu, logvar, beta=beta)
        total += loss.item()
        recon_sum += recon.item()
        kl_sum += kl.item()
    n = len(loader)
    return total / n, recon_sum / n, kl_sum / n


@torch.no_grad()
def save_reconstructions(model, dataset, device, path, n=60):
    model.eval()
    indices = np.random.choice(len(dataset), n, replace=False)
    originals, reconstructions = [], []
    for i in indices:
        img, _, _ = dataset[i]
        img = img.unsqueeze(0).to(device)
        recon, _, _ = model(img)
        originals.append(img.cpu().squeeze().numpy())
        reconstructions.append(recon.cpu().squeeze().numpy())
    combined = []
    for o, r in zip(originals, reconstructions):
        combined.extend([o, r])
    save_image_grid(np.array(combined), path, nrow=12, title="Orig | Recon pairs")


@torch.no_grad()
def encode_dataset(model, loader, device):
    """Encode entire loader; returns (z_mu, labels)."""
    model.eval()
    all_mu, all_labels = [], []
    for imgs, labels, _ in loader:
        imgs = imgs.to(device)
        mu, _ = model.encode(imgs)
        all_mu.append(mu.cpu().numpy())
        all_labels.append(labels.numpy())
    return np.concatenate(all_mu), np.concatenate(all_labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--beta", type=float, default=1.0,
                        help="KL weight in beta-VAE loss")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device()
    os.makedirs(CKPT_DIR, exist_ok=True)
    print(f"Device: {device} | Latent dim: {args.latent_dim} | Beta: {args.beta}")

    # Data
    prepare_data()
    train_ds = RotatedMNISTDataset("train")
    test_ds = RotatedMNISTDataset("test")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=0)

    # Model
    model = VAE(latent_dim=args.latent_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_loss = float("inf")
    ckpt_path = os.path.join(CKPT_DIR, "vae.pt")

    print(f"\n{'Epoch':>6}  {'Train':>10}  {'Val':>10}  {'Recon':>10}  {'KL':>8}")
    print("-" * 52)

    for epoch in range(1, args.epochs + 1):
        tr_loss, _, _ = train_one_epoch(model, train_loader, optimizer, device, args.beta)
        val_loss, val_recon, val_kl = evaluate(model, test_loader, device, args.beta)
        scheduler.step()

        print(f"{epoch:>6}  {tr_loss:>10.3f}  {val_loss:>10.3f}  "
              f"{val_recon:>10.3f}  {val_kl:>8.3f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "epoch": epoch,
                "latent_dim": args.latent_dim,
                "state_dict": model.state_dict(),
                "val_loss": val_loss,
            }, ckpt_path)

    print(f"\nBest val loss: {best_val_loss:.3f}  →  saved to {ckpt_path}")

    # Load best checkpoint for visualisation
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])

    # Save reconstruction grid
    recon_path = os.path.join(CKPT_DIR, "vae_recon.png")
    save_reconstructions(model, test_ds, device, recon_path)

    # Save latent space plot
    print("Encoding test set for latent space visualisation …")
    z_mu, labels = encode_dataset(model, test_loader, device)
    latent_path = os.path.join(CKPT_DIR, "vae_latent.png")
    plot_latent_space(z_mu, labels, latent_path)

    print("\n=== VAE training complete ===")
    print(f"  Checkpoint : {ckpt_path}")
    print(f"  Recons     : {recon_path}")
    print(f"  Latent plot: {latent_path}")


if __name__ == "__main__":
    main()
