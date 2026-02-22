"""
unsupervised_symmetry.py — Task 3: Unsupervised Symmetry Discovery via Lie Algebra

Approach (Dehmamy et al. style):
  - Learn K skew-symmetric generators {A_k} acting on the latent space.
  - A transformation G(θ, k) = exp(θ * A_k) applied to z should preserve the
    VAE decoder output (i.e., the decoded image should look similar to the
    original, verified via a pre-trained digit classifier / reconstruction loss).
  - The generators are trained to minimise a "symmetry loss" = distance between
    decode(G z) and decode(z), subject to a diversity regulariser.

Reference:
  Dehmamy et al., "Automatic Symmetry Discovery with Lie Algebra Convolutional
  Network" (NeurIPS 2021) — https://arxiv.org/abs/2109.10399

Usage:
    python src/unsupervised_symmetry.py [--n-generators 4] [--epochs 50]
Outputs:
    checkpoints/sym_generators.pt    — discovered generator matrices
    checkpoints/sym_orbits.png       — orbit visualisation in latent PCA space
    checkpoints/sym_rotation_check.png — rotation alignment check
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

sys.path.insert(0, os.path.dirname(__file__))
from vae import VAE
from dataset import RotatedMNISTDataset, prepare_data
from utils import set_seed, get_device

CKPT_DIR = os.path.join(os.path.dirname(__file__), "..", "checkpoints")


# ---------------------------------------------------------------------------
# Lie Algebra Generator Module
# ---------------------------------------------------------------------------

class LieGenerators(nn.Module):
    """
    Learns K skew-symmetric matrices {A_k} of size (latent_dim x latent_dim).
    Skew-symmetry is enforced: A = W - W^T (so exp(theta*A) is orthogonal).
    """

    def __init__(self, latent_dim: int, n_generators: int):
        super().__init__()
        self.latent_dim = latent_dim
        self.n_generators = n_generators
        # Raw weight matrices; skew-symmetry enforced in forward via W - W^T
        self.W = nn.Parameter(
            torch.randn(n_generators, latent_dim, latent_dim) * 0.1
        )

    def get_generators(self) -> torch.Tensor:
        """Returns (K, D, D) skew-symmetric matrices."""
        return self.W - self.W.transpose(-1, -2)

    def apply(self, z: torch.Tensor, k: int, theta: float) -> torch.Tensor:
        """
        Apply G_k(theta) = exp(theta * A_k) to z.
        z    : (B, D)
        Returns (B, D)
        """
        A = self.get_generators()[k]          # (D, D)
        G = torch.linalg.matrix_exp(theta * A)  # (D, D)
        return z @ G.T


# ---------------------------------------------------------------------------
# Digit Classifier (frozen) — used as the "logit-preserving" criterion
# ---------------------------------------------------------------------------

class DigitClassifier(nn.Module):
    """Lightweight CNN classifier trained on original (angle=0) images."""

    def __init__(self, n_classes: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),                         # 14x14
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),                         # 7x7
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 64), nn.ReLU(),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def train_classifier(vae, device, epochs=10, batch_size=256) -> DigitClassifier:
    """Train a small classifier on original (angle 0) latent/image MNIST digits."""
    prepare_data()
    ds = RotatedMNISTDataset("train")
    # Only grab angle=0 images
    all_imgs, all_labels = [], []
    for img, label, angle_idx in ds:
        if angle_idx == 0:
            all_imgs.append(img)
            all_labels.append(label)
    imgs_t = torch.stack(all_imgs)              # (N, 1, 28, 28)
    # Map labels 1,2 -> 0,1
    labels_t = torch.tensor([l - 1 for l in all_labels])
    loader = DataLoader(TensorDataset(imgs_t, labels_t),
                        batch_size=batch_size, shuffle=True)

    clf = DigitClassifier(n_classes=2).to(device)
    opt = optim.Adam(clf.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    print(f"\nTraining digit classifier for {epochs} epochs …")
    for ep in range(1, epochs + 1):
        clf.train()
        total, correct = 0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = clf(x)
            loss = criterion(logits, y)
            loss.backward()
            opt.step()
            total += y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
        if ep % 5 == 0 or ep == 1:
            print(f"  Epoch {ep:>3}/{epochs}  Acc={100 * correct / total:.1f}%")
    clf.eval()
    return clf


# ---------------------------------------------------------------------------
# Symmetry Loss
# ---------------------------------------------------------------------------

def symmetry_loss(vae, generators, clf, z_batch, device,
                  n_thetas=4, lambda_recon=1.0, lambda_logit=1.0):
    """
    Batched symmetry loss: all K*n_thetas transformed latent vectors are
    decoded and classified in a single forward pass each, rather than in a
    nested Python loop. This gives a ~K*n_thetas× speed-up.

    For each generator k and a set of theta values:
      - Reconstruction preservation loss: ||decode(G z) - decode(z)||^2
      - Logit preservation loss: KL( softmax(clf(decode(G z))) || softmax(clf(decode(z))) )
    """
    B = z_batch.shape[0]
    thetas = torch.linspace(0, 2 * np.pi, n_thetas + 1, device=device)[1:]  # (T,)
    K = generators.n_generators
    T = thetas.shape[0]

    generators_mats = generators.get_generators()   # (K, D, D)

    # --- compute x_orig and p_orig once ---
    with torch.no_grad():
        x_orig = vae.decode(z_batch)                              # (B, 1, 28, 28)
        p_orig = torch.softmax(clf(x_orig), dim=-1).detach()     # (B, 2)

    # --- build all (K*T) rotation matrices at once ---
    # thetas: (T,), generators_mats: (K, D, D)
    # scaled: (K, T, D, D)
    scaled = thetas.view(1, T, 1, 1) * generators_mats.unsqueeze(1)
    # G_all: (K*T, D, D)
    G_all = torch.linalg.matrix_exp(scaled.reshape(K * T, *generators_mats.shape[1:]))

    # --- apply each rotation to the whole batch: (K*T, B, D) ---
    # z_batch: (B, D) → (1, B, D) broadcast with G_all transposed (K*T, D, D)
    z_all = (z_batch.unsqueeze(0) @ G_all.transpose(-1, -2))  # (K*T, B, D)
    z_all_flat = z_all.reshape(K * T * B, z_batch.shape[-1])  # (K*T*B, D)

    # --- single batched decode + classify ---
    x_trans_flat = vae.decode(z_all_flat)                        # (K*T*B, 1, 28, 28)
    p_trans_flat = torch.softmax(clf(x_trans_flat), dim=-1)      # (K*T*B, 2)

    # --- expand originals for broadcasting ---
    x_orig_exp = x_orig.unsqueeze(0).expand(K * T, -1, -1, -1, -1).reshape(K * T * B, *x_orig.shape[1:])
    p_orig_exp = p_orig.unsqueeze(0).expand(K * T, -1, -1).reshape(K * T * B, -1)

    recon_loss_total = torch.mean((x_trans_flat - x_orig_exp) ** 2) * (K * T)
    kl = torch.sum(p_orig_exp * (torch.log(p_orig_exp + 1e-8) - torch.log(p_trans_flat + 1e-8)), dim=-1)
    logit_loss_total = torch.mean(kl) * (K * T)

    return lambda_recon * recon_loss_total, lambda_logit * logit_loss_total


def diversity_regulariser(generators: LieGenerators) -> torch.Tensor:
    """
    Encourage generators to be orthogonal in the space of matrices
    (inner product = Frobenius dot product), to prevent learning duplicate generators.
    """
    G = generators.get_generators()   # (K, D, D)
    K = G.shape[0]
    G_flat = G.reshape(K, -1)          # (K, D*D)
    # Gram matrix of generator inner products
    gram = G_flat @ G_flat.T           # (K, K)
    # Penalise off-diagonal elements
    off_diag = gram - torch.diag(torch.diag(gram))
    return torch.sum(off_diag ** 2) / (K * (K - 1) + 1e-8)


# ---------------------------------------------------------------------------
# Rotation alignment check
# ---------------------------------------------------------------------------

@torch.no_grad()
def check_rotation_alignment(vae, generators, test_ds, device, n_samples=200):
    """
    For each discovered generator, measure how well it approximates image-space rotation.
    We compute: for a 30° pixel rotation, which generator (and theta) minimise
    the distance between decode(G z) and the true rotated image?
    """
    print("\n=== Rotation Alignment Check ===")
    K = generators.n_generators
    generators.eval()
    vae.eval()

    # Sample original and 30°-rotated images
    ds = RotatedMNISTDataset("test", return_pairs=True)
    indices = np.random.choice(len(ds) // 11, n_samples, replace=False)

    msgs_per_gen = {k: [] for k in range(K)}

    for si in indices:
        pair_idx = si * 11 + 0   # angle_idx=1 → 30°
        if pair_idx >= len(ds):
            continue
        img_o, img_r, angle_idx, _ = ds[pair_idx]  # angle_idx should be 1
        img_o_t = img_o.unsqueeze(0).to(device)
        img_r_t = img_r.unsqueeze(0).to(device)
        mu_o, _ = vae.encode(img_o_t)

        for k in range(K):
            A = generators.get_generators()[k]
            best_mse = float("inf")
            for theta_val in np.linspace(0, 2 * np.pi, 36):
                G = torch.linalg.matrix_exp(theta_val * A)
                z_t = mu_o @ G.T
                x_pred = vae.decode(z_t)
                mse = torch.mean((x_pred - img_r_t) ** 2).item()
                best_mse = min(best_mse, mse)
            msgs_per_gen[k].append(best_mse)

    print(f"{'Generator':>12}  {'Mean best MSE vs 30°-rot':>25}")
    print("-" * 42)
    for k in range(K):
        mean_mse = np.mean(msgs_per_gen[k])
        print(f"  gen_{k:>2}          {mean_mse:>25.6f}")

    best_gen = min(msgs_per_gen, key=lambda k: np.mean(msgs_per_gen[k]))
    print(f"\n→ Generator {best_gen} best aligns with 30° rotation.")
    return best_gen


# ---------------------------------------------------------------------------
# Orbit visualisation
# ---------------------------------------------------------------------------

@torch.no_grad()
def plot_orbits(vae, generators, test_ds, device, pca_dim=2, n_orbits=6):
    """Plot orbits in PCA space for each generator to show closed loops."""
    vae.eval(); generators.eval()

    # Sample a few starting points
    ds = RotatedMNISTDataset("test")
    indices = np.random.choice(len(ds), n_orbits * 12, replace=False)[::12]
    start_zs = []
    for si in indices:
        img, _, _ = ds[si]
        mu, _ = vae.encode(img.unsqueeze(0).to(device))
        start_zs.append(mu.cpu().numpy()[0])
    start_zs = np.array(start_zs)   # (n_orbits, D)

    # Fit PCA on encoded test data
    all_zs = []
    for img, _, _ in ds:
        mu, _ = vae.encode(img.unsqueeze(0).to(device))
        all_zs.append(mu.cpu().numpy()[0])
        if len(all_zs) >= 2000:
            break
    pca = PCA(n_components=pca_dim)
    pca.fit(all_zs)

    K = generators.n_generators
    thetas = np.linspace(0, 2 * np.pi, 50)

    fig, axes = plt.subplots(1, K, figsize=(4 * K, 4))
    if K == 1:
        axes = [axes]

    for k in range(K):
        A = generators.get_generators()[k].detach()
        ax = axes[k]
        ax.set_title(f"Generator {k}")
        for z0 in start_zs:
            orbit = []
            z0_t = torch.tensor(z0, device=device).unsqueeze(0)
            for theta in thetas:
                G = torch.linalg.matrix_exp(
                    torch.tensor(theta, dtype=torch.float32, device=device) * A
                )
                z_t = z0_t @ G.T
                orbit.append(z_t.cpu().numpy()[0])
            orbit = np.array(orbit)   # (50, D)
            orbit_2d = pca.transform(orbit)
            ax.plot(orbit_2d[:, 0], orbit_2d[:, 1], alpha=0.7)
            ax.scatter(orbit_2d[0, 0], orbit_2d[0, 1], c="red", s=20, zorder=5)
        ax.set_xlabel("PC1"); ax.set_ylabel("PC2")

    plt.suptitle("Latent Space Orbits Under Discovered Generators (PCA 2D)", fontsize=11)
    plt.tight_layout()
    path = os.path.join(CKPT_DIR, "sym_orbits.png")
    plt.savefig(path, dpi=100)
    plt.close()
    print(f"Saved orbit plot → {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--n-generators", type=int, default=4,
                        help="Number of Lie algebra generators to discover")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--clf-epochs", type=int, default=15,
                        help="Epochs to train the auxiliary digit classifier")
    parser.add_argument("--lambda-recon", type=float, default=1.0)
    parser.add_argument("--lambda-logit", type=float, default=2.0,
                        help="Weight for logit-preserving loss term")
    parser.add_argument("--lambda-div", type=float, default=0.1,
                        help="Weight for generator diversity regulariser")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device()
    print(f"Device: {device} | Generators: {args.n_generators}")

    # Load VAE
    vae_ckpt = os.path.join(CKPT_DIR, "vae.pt")
    assert os.path.exists(vae_ckpt), f"VAE checkpoint not found: {vae_ckpt}."
    ckpt = torch.load(vae_ckpt, map_location=device)
    latent_dim = ckpt.get("latent_dim", args.latent_dim)
    vae = VAE(latent_dim=latent_dim).to(device)
    vae.load_state_dict(ckpt["state_dict"])
    vae.eval()
    # Freeze VAE
    for p in vae.parameters():
        p.requires_grad_(False)
    print(f"Loaded VAE (latent_dim={latent_dim})")

    # Train auxiliary classifier (frozen during generator training)
    clf = train_classifier(vae, device, epochs=args.clf_epochs)
    for p in clf.parameters():
        p.requires_grad_(False)

    # Pre-encode training data
    print("\nEncoding training dataset …")
    prepare_data()
    train_ds = RotatedMNISTDataset("train")
    train_loader = DataLoader(train_ds, batch_size=512, shuffle=False, num_workers=0)
    all_z = []
    with torch.no_grad():
        for imgs, _, _ in train_loader:
            mu, _ = vae.encode(imgs.to(device))
            all_z.append(mu.cpu())
    all_z = torch.cat(all_z)   # (N_total, D)
    print(f"Encoded {len(all_z)} latent vectors")

    z_dataset = TensorDataset(all_z)
    z_loader = DataLoader(z_dataset, batch_size=args.batch_size, shuffle=True)

    # Lie algebra generators
    generators = LieGenerators(latent_dim=latent_dim, n_generators=args.n_generators).to(device)
    optimizer = optim.Adam(generators.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    print(f"\n{'Epoch':>6}  {'Recon':>10}  {'Logit':>10}  {'Div':>8}  {'Total':>10}")
    print("-" * 52)

    best_total = float("inf")
    ckpt_path = os.path.join(CKPT_DIR, "sym_generators.pt")

    for epoch in range(1, args.epochs + 1):
        generators.train()
        ep_recon, ep_logit, ep_div, ep_total = 0.0, 0.0, 0.0, 0.0

        for (z_batch,) in z_loader:
            z_batch = z_batch.to(device)
            optimizer.zero_grad()

            recon_l, logit_l = symmetry_loss(
                vae, generators, clf, z_batch, device,
                lambda_recon=args.lambda_recon,
                lambda_logit=args.lambda_logit,
            )
            div_l = diversity_regulariser(generators)
            total_l = recon_l + logit_l + args.lambda_div * div_l

            total_l.backward()
            torch.nn.utils.clip_grad_norm_(generators.parameters(), 1.0)
            optimizer.step()

            ep_recon += recon_l.item()
            ep_logit += logit_l.item()
            ep_div += div_l.item()
            ep_total += total_l.item()

        n = len(z_loader)
        ep_recon /= n; ep_logit /= n; ep_div /= n; ep_total /= n
        scheduler.step()

        print(f"{epoch:>6}  {ep_recon:>10.4f}  {ep_logit:>10.4f}  "
              f"{ep_div:>8.4f}  {ep_total:>10.4f}")

        if ep_total < best_total:
            best_total = ep_total
            torch.save({
                "latent_dim": latent_dim,
                "n_generators": args.n_generators,
                "state_dict": generators.state_dict(),
            }, ckpt_path)

    print(f"\nBest total loss: {best_total:.4f}  →  {ckpt_path}")

    # Load best checkpoint
    gen_ckpt = torch.load(ckpt_path, map_location=device)
    generators.load_state_dict(gen_ckpt["state_dict"])
    generators.eval()

    # Orbit visualisation
    test_ds = RotatedMNISTDataset("test")
    plot_orbits(vae, generators, test_ds, device)

    # Rotation alignment check
    check_rotation_alignment(vae, generators, test_ds, device)

    print("\n=== Unsupervised symmetry discovery complete ===")
    print(f"  Generators : {ckpt_path}")
    print(f"  Orbit plot : checkpoints/sym_orbits.png")


if __name__ == "__main__":
    main()
