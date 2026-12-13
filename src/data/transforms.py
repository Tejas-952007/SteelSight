"""Image preprocessing and augmentation transforms for SteelSight.

Augmentations are strictly restricted to the training split to prevent leakage.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image
from torchvision import transforms

from src.config import IMAGE_SIZE

# ImageNet normalization constants (used with 3-channel replicated grayscale for ResNet18)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def preprocess_grayscale(
    image: np.ndarray,
    image_size: tuple[int, int] = IMAGE_SIZE,
) -> np.ndarray:
    """Convert an image array to resized 2D uint8 grayscale.

    Accepts grayscale (H, W) or BGR/BGRA (H, W, C) numpy arrays.
    """
    if image is None or image.size == 0:
        raise ValueError("Input image is empty or None.")

    if image.ndim == 3:
        if image.shape[2] == 4:
            gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        elif image.shape[2] == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            raise ValueError(f"Unsupported channel count: {image.shape[2]}")
    elif image.ndim == 2:
        gray = image
    else:
        raise ValueError(f"Unsupported image dimensions: {image.shape}")

    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)

    if gray.shape[:2] != image_size:
        # OpenCV expects (width, height)
        gray = cv2.resize(gray, (image_size[1], image_size[0]), interpolation=cv2.INTER_AREA)

    return gray


def load_grayscale_image(path: str, image_size: tuple[int, int] = IMAGE_SIZE) -> np.ndarray:
    """Read an image file from disk and return resized 2D uint8 grayscale."""
    raw = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if raw is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return preprocess_grayscale(raw, image_size=image_size)


class RandomMillDisturbance:
    """Apply mild, realistic rolling-mill disturbances (motion blur, noise, contrast) on train only."""

    def __init__(self, p: float = 0.5, seed: int | None = None) -> None:
        self.p = p
        self.rng = np.random.default_rng(seed)

    def __call__(self, img: Image.Image) -> Image.Image:
        if self.rng.random() > self.p:
            return img

        arr = np.array(img, dtype=np.uint8)
        choice = self.rng.choice(["motion_blur", "noise", "contrast"])

        if choice == "motion_blur":
            ksize = int(self.rng.choice([5, 7, 9]))
            k = np.zeros((ksize, ksize), dtype=np.float32)
            k[ksize // 2, :] = 1.0 / ksize
            arr = cv2.filter2D(arr, -1, k)
        elif choice == "noise":
            sigma = float(self.rng.uniform(6.0, 18.0))
            noisy = arr.astype(np.float32) + self.rng.normal(0.0, sigma, size=arr.shape)
            arr = np.clip(noisy, 0, 255).astype(np.uint8)
        else:
            alpha = float(self.rng.uniform(0.55, 1.35))
            mean = float(arr.mean())
            arr = np.clip(mean + alpha * (arr.astype(np.float32) - mean), 0, 255).astype(np.uint8)

        return Image.fromarray(arr, mode="L")


def get_train_transforms(
    image_size: tuple[int, int] = IMAGE_SIZE,
    hardened: bool = False,
) -> transforms.Compose:
    """Augmentation pipeline applied ONLY during training."""
    ops: list[object] = []
    if hardened:
        ops.append(RandomMillDisturbance(p=0.55))
    ops.extend(
        [
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return transforms.Compose(ops)


def get_eval_transforms(image_size: tuple[int, int] = IMAGE_SIZE) -> transforms.Compose:
    """Deterministic preprocessing pipeline for validation, test, and inference."""
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
