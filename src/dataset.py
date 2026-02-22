"""
dataset.py — Task 1: Dataset Preparation
Filters MNIST to digits 1 & 2, rotates each sample in 30° steps,
and saves the result as data/rotated_mnist.npz.

Usage:
    python src/dataset.py
"""

import os
import argparse
import numpy as np
from PIL import Image
import torchvision
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset, DataLoader
import torch

ANGLES = list(range(0, 360, 30))   # 12 orientations: 0, 30, ..., 330
DIGITS = [1, 2]
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_rotated_split(split: str, root: str) -> tuple:
    """
    Download MNIST, filter to DIGITS, rotate each image at all ANGLES.

    Returns:
        images  : (N, num_angles, 28, 28)  float32 in [0, 1]
        labels  : (N,)                     int (original digit label)
        angles  : (num_angles,)            int array of rotation angles
    """
    is_train = split == "train"
    dataset = torchvision.datasets.MNIST(
        root=root, train=is_train, download=True
    )

    # Filter to target digits
    mask = torch.isin(dataset.targets, torch.tensor(DIGITS))
    imgs = dataset.data[mask].numpy().astype(np.float32) / 255.0  # (N, 28, 28)
    labels = dataset.targets[mask].numpy()

    print(f"[{split}] Total samples after filtering: {len(labels)}")

    # Rotate
    num_angles = len(ANGLES)
    rotated = np.zeros((len(imgs), num_angles, 28, 28), dtype=np.float32)
    for i, img in enumerate(imgs):
        pil = Image.fromarray((img * 255).astype(np.uint8), mode="L")
        for j, angle in enumerate(ANGLES):
            rot = TF.rotate(pil, angle, fill=0)
            rotated[i, j] = np.array(rot, dtype=np.float32) / 255.0
        if (i + 1) % 1000 == 0:
            print(f"  rotated {i + 1}/{len(imgs)}", end="\r")
    print()

    return rotated, labels, np.array(ANGLES, dtype=np.int32)


def prepare_data(root: str = None) -> str:
    """Prepare and save the rotated MNIST dataset. Returns path to .npz file."""
    if root is None:
        root = os.path.join(DATA_DIR, "raw")
    os.makedirs(DATA_DIR, exist_ok=True)
    out_path = os.path.join(DATA_DIR, "rotated_mnist.npz")

    if os.path.exists(out_path):
        print(f"Dataset already exists at {out_path}. Skipping preparation.")
        return out_path

    print("=== Preparing rotated MNIST dataset ===")
    train_imgs, train_labels, angles = _build_rotated_split("train", root)
    test_imgs, test_labels, _ = _build_rotated_split("test", root)

    np.savez_compressed(
        out_path,
        train_images=train_imgs,    # (N_train, 12, 28, 28)
        train_labels=train_labels,  # (N_train,)
        test_images=test_imgs,      # (N_test, 12, 28, 28)
        test_labels=test_labels,    # (N_test,)
        angles=angles,              # (12,)
    )
    print(f"Saved → {out_path}")
    print(f"  Train: {train_imgs.shape}, Test: {test_imgs.shape}")
    return out_path


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------

class RotatedMNISTDataset(Dataset):
    """
    Iterable over (image, label, angle_idx) tuples.
    Each original MNIST image generates 12 samples (one per rotation).
    Setting `return_pairs=True` returns (img_orig, img_rotated, angle_idx).
    """

    def __init__(
        self,
        split: str = "train",
        npz_path: str = None,
        return_pairs: bool = False,
        transform=None,
    ):
        if npz_path is None:
            npz_path = os.path.join(DATA_DIR, "rotated_mnist.npz")
        if not os.path.exists(npz_path):
            prepare_data()

        data = np.load(npz_path)
        key_images = f"{split}_images"
        key_labels = f"{split}_labels"
        self.images = data[key_images]   # (N, 12, 28, 28)
        self.labels = data[key_labels]   # (N,)
        self.angles = data["angles"]     # (12,)
        self.return_pairs = return_pairs
        self.transform = transform
        self.n_samples = len(self.labels)
        self.n_angles = len(self.angles)

    def __len__(self):
        if self.return_pairs:
            # Each sample × each non-zero angle as "rotated"
            return self.n_samples * (self.n_angles - 1)
        else:
            return self.n_samples * self.n_angles

    def __getitem__(self, idx):
        if self.return_pairs:
            sample_idx = idx // (self.n_angles - 1)
            angle_idx = (idx % (self.n_angles - 1)) + 1  # skip angle 0
            img_orig = torch.tensor(self.images[sample_idx, 0]).unsqueeze(0)   # (1,28,28)
            img_rot = torch.tensor(self.images[sample_idx, angle_idx]).unsqueeze(0)
            label = int(self.labels[sample_idx])
            if self.transform:
                img_orig = self.transform(img_orig)
                img_rot = self.transform(img_rot)
            return img_orig, img_rot, angle_idx, label
        else:
            sample_idx = idx // self.n_angles
            angle_idx = idx % self.n_angles
            img = torch.tensor(self.images[sample_idx, angle_idx]).unsqueeze(0)  # (1,28,28)
            label = int(self.labels[sample_idx])
            if self.transform:
                img = self.transform(img)
            return img, label, angle_idx


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=None, help="Where to download raw MNIST")
    args = parser.parse_args()

    path = prepare_data(root=args.data_root)

    # Quick sanity check
    ds = RotatedMNISTDataset("train", npz_path=path)
    print(f"\nDataset length (train, flat): {len(ds)}")
    img, label, angle_idx = ds[0]
    print(f"Sample shape: {img.shape}, label: {label}, angle_idx: {angle_idx}")

    ds_pairs = RotatedMNISTDataset("train", npz_path=path, return_pairs=True)
    print(f"Dataset length (train, pairs): {len(ds_pairs)}")
    img_o, img_r, a_idx, lbl = ds_pairs[0]
    print(f"Pair shapes: {img_o.shape}, {img_r.shape}, angle_idx: {a_idx}, label: {lbl}")
