"""
vae.py — Task 1: Variational Autoencoder
CNN-based VAE for 28×28 grayscale images. Latent dim = 16 by default.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    """
    Maps (B, 1, 28, 28) → (B, latent_dim) mean + (B, latent_dim) log-var.
    Architecture: Conv → BN → ReLU stack, then two linear heads.
    """

    def __init__(self, latent_dim: int = 16):
        super().__init__()
        self.latent_dim = latent_dim

        self.conv = nn.Sequential(
            # (B,  1, 28, 28) → (B, 32, 14, 14)
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            # (B, 32, 14, 14) → (B, 64,  7,  7)
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            # (B, 64,  7,  7) → (B,128,  4,  4)   [floor((7+2-4)/2) + 1 = 3 → padding=1 → 4]
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        # 128 * 4 * 4 = 2048
        self.flatten_dim = 128 * 4 * 4

        self.fc_mu = nn.Linear(self.flatten_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.flatten_dim, latent_dim)

    def forward(self, x: torch.Tensor):
        h = self.conv(x)
        h = h.view(h.size(0), -1)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar


class Decoder(nn.Module):
    """
    Maps (B, latent_dim) → (B, 1, 28, 28).
    Architecture: linear → reshape → TransposedConv stack.
    """

    def __init__(self, latent_dim: int = 16):
        super().__init__()
        self.latent_dim = latent_dim

        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 128 * 4 * 4),
            nn.ReLU(inplace=True),
        )

        self.deconv = nn.Sequential(
            # (B,128,  4,  4) → (B, 64,  7,  7)
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=0),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            # (B, 64,  7,  7) → (B, 32, 14, 14)
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            # (B, 32, 14, 14) → (B,  1, 28, 28)
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),   # pixel values in [0,1]
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z)
        h = h.view(h.size(0), 128, 4, 4)
        return self.deconv(h)


class VAE(nn.Module):
    """
    Full VAE combining Encoder + Decoder.
    Provides encode(), decode(), and forward() (encode → reparameterise → decode).
    """

    def __init__(self, latent_dim: int = 16):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = Encoder(latent_dim)
        self.decoder = Decoder(latent_dim)

    # ------------------------------------------------------------------
    def encode(self, x: torch.Tensor):
        """Return (mu, logvar)."""
        return self.encoder(x)

    def reparameterise(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterisation trick: z = mu + eps * std, eps ~ N(0,I)."""
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu  # deterministic at eval time

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor):
        """Returns (x_recon, mu, logvar)."""
        mu, logvar = self.encode(x)
        z = self.reparameterise(mu, logvar)
        x_recon = self.decode(z)
        return x_recon, mu, logvar

    # ------------------------------------------------------------------
    @staticmethod
    def loss(x: torch.Tensor, x_recon: torch.Tensor, mu: torch.Tensor,
             logvar: torch.Tensor, beta: float = 1.0) -> tuple:
        """
        ELBO loss = Reconstruction loss (BCE) + beta * KL divergence.
        Returns (total_loss, recon_loss, kl_loss) — all scalar tensors.
        """
        recon = F.binary_cross_entropy(x_recon, x, reduction="sum") / x.size(0)
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
        return recon + beta * kl, recon, kl


if __name__ == "__main__":
    # Quick shape check
    model = VAE(latent_dim=16)
    x = torch.randn(4, 1, 28, 28)
    x_recon, mu, logvar = model(x)
    print(f"Input:       {x.shape}")
    print(f"Recon:       {x_recon.shape}")
    print(f"mu:          {mu.shape}")
    print(f"logvar:      {logvar.shape}")
    total, recon, kl = VAE.loss(x.clamp(0, 1), x_recon, mu, logvar)
    print(f"Loss total={total.item():.2f}  recon={recon.item():.2f}  kl={kl.item():.2f}")
