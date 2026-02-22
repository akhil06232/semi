"""Shared utilities for the Symmetry Discovery project."""

import os
import numpy as np
import matplotlib.pyplot as plt
import torch


def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_image_grid(images: np.ndarray, path: str, nrow: int = 12, title: str = ""):
    """
    images: (N, H, W) or (N, 1, H, W) float array in [0,1]
    """
    if images.ndim == 4:
        images = images[:, 0]
    n = len(images)
    ncols = min(nrow, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 1.2, nrows * 1.2))
    axes = np.array(axes).reshape(nrows, ncols)
    for i in range(nrows):
        for j in range(ncols):
            ax = axes[i, j]
            idx = i * ncols + j
            if idx < n:
                ax.imshow(images[idx], cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"Saved image grid → {path}")


def plot_latent_space(z: np.ndarray, labels: np.ndarray, path: str, title: str = "Latent Space (PCA 2D)"):
    """PCA-reduce z to 2D and scatter-plot with colour = label."""
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2)
    z2 = pca.fit_transform(z)
    fig, ax = plt.subplots(figsize=(6, 5))
    sc = ax.scatter(z2[:, 0], z2[:, 1], c=labels, cmap="tab10", s=4, alpha=0.6)
    plt.colorbar(sc, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    plt.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, dpi=100)
    plt.close()
    print(f"Saved latent plot → {path}")


def matrix_exp_approx(A: torch.Tensor, theta: float, n_terms: int = 10) -> torch.Tensor:
    """Compute matrix exponential exp(theta * A) via Taylor series."""
    A_scaled = theta * A
    result = torch.eye(A.shape[0], device=A.device, dtype=A.dtype)
    term = torch.eye(A.shape[0], device=A.device, dtype=A.dtype)
    for k in range(1, n_terms + 1):
        term = term @ A_scaled / k
        result = result + term
    return result
