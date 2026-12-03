"""Train a custom StarDist model for focal adhesion segmentation.

This script:
1. Loads raw images and binary masks from directories
2. Converts binary masks to instance labels (using connected components)
3. Optionally computes multiscale image features
4. Trains a StarDist2D model
5. Saves the trained model for inference

Example usage:
    python train_stardist.py \\
        --images_dir data/train/images \\
        --masks_dir data/train/masks \\
        --model_name my_fa_model \\
        --model_basedir models \\
        --epochs 100 \\
        --steps_per_epoch 200
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Tuple, List

import numpy as np
import tifffile as tiff
from glob import glob
from skimage.measure import label as connected_components
from stardist import fill_label_holes, calculate_extents, gputools_available
from stardist.models import Config2D, StarDist2D
from csbdeep.utils import normalize
from fa_tracking.segmentation import apply_multiscale_features

def load_image_pairs(
    images_dir: str,
    masks_dir: str,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Load matching raw images and binary masks from directories.

    Assumes:
    - Images and masks have same filenames (or sorted order matches)
    - Binary masks: 0 = background, >0 = foreground
    - Returns list of 2D arrays
    """
    image_files = sorted(glob(str(Path(images_dir) / "*.tif*")))
    mask_files = sorted(glob(str(Path(masks_dir) / "*.tif*")))

    if len(image_files) != len(mask_files):
        raise ValueError(
            f"Number of images ({len(image_files)}) != number of masks ({len(mask_files)})"
        )

    if not image_files:
        raise FileNotFoundError(f"No tiff files found in {images_dir}")

    print(f"[INFO] Found {len(image_files)} image-mask pairs")

    images = []
    masks = []

    for img_path, mask_path in zip(image_files, mask_files):
        if Path(img_path).name != Path(mask_path).name:
            raise ValueError(f"Image/mask filename mismatch: {img_path} vs {mask_path}")
        img = tiff.imread(img_path)
        mask = tiff.imread(mask_path)

        # Ensure 2D
        if img.ndim != 2:
            raise ValueError(f"Expected 2D image, got shape {img.shape} for {img_path}")
        if mask.shape != img.shape:
            raise ValueError(f"Image/mask shapes differ: {img.shape} vs {mask.shape} for {mask_path}")

        images.append(img.astype(np.float32))
        masks.append(mask)

    return images, masks

def binary_to_instance_labels(binary_mask: np.ndarray) -> np.ndarray:
    """Convert binary mask to instance labels using connected components.

    Parameters
    ----------
    binary_mask : 2D array
        Binary mask where >0 is foreground

    Returns
    -------
    labels : 2D array
        Instance labels (0=background, 1..N=objects)
    """
    binary = binary_mask > 0
    labels = connected_components(binary, connectivity=1)
    return labels.astype(np.int32)

def preprocess_data(
    images: List[np.ndarray],
    masks: List[np.ndarray],
    sigmas: Tuple[float, ...] = (2.0, 4.0),
    apply_features: bool = True,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Preprocess images and masks for training.

    Parameters
    ----------
    images : list of 2D arrays
        Raw images
    masks : list of 2D arrays
        Binary masks
    sigmas : list of float
        Sigma values for multi-scale features
    apply_features : bool
        If True, apply multi-scale Gaussian features
        If False, just normalize images

    Returns
    -------
    X : list of arrays
        Preprocessed images (2D if not apply_features, 3D if apply_features)
    Y : list of 2D arrays
        Instance label masks
    """
    X = []
    Y = []

    print(f"[INFO] Preprocessing {len(images)} images...")
    for i, (img, mask) in enumerate(zip(images, masks)):
        # Normalize image to [0, 1]
        img_norm = normalize(img, 1, 99.8, axis=(0, 1))

        # Apply multi-scale features if requested
        if apply_features:
            img_processed = apply_multiscale_features(img_norm, sigmas=sigmas)
            print(f"[INFO] Image {i+1}: shape {img_processed.shape} with {img_processed.shape[-1]} feature channels")
        else:
            img_processed = img_norm

        # Convert binary mask to instance labels
        labels = binary_to_instance_labels(mask)
        labels = fill_label_holes(labels)

        print(f"[INFO] Mask {i+1}: {labels.max()} objects detected")

        X.append(img_processed)
        Y.append(labels)

    return X, Y

def train_model(
    X: List[np.ndarray],
    Y: List[np.ndarray],
    X_val: List[np.ndarray],
    Y_val: List[np.ndarray],
    model_name: str,
    model_basedir: str,
    n_rays: int = 32,
    grid: Tuple[int, int] = (2, 2),
    epochs: int = 100,
    steps_per_epoch: int = 200,
    batch_size: int = 4,
    patch_size: Tuple[int, int] = (256, 256),
    use_gpu: bool = True,
    val_patches: int = 24,
    seed: int = 42,
) -> StarDist2D:
    """Train a StarDist2D model.

    Parameters
    ----------
    X : list of arrays
        Training images (2D or 3D with channels)
    Y : list of 2D arrays
        Instance label masks
    model_name : str
        Name for the model
    model_basedir : str
        Directory to save the model
    n_rays : int
        Number of radial directions for star-convex polygon
    grid : tuple
        Subsampling grid (e.g., (2,2) for 2x downsampling)
    epochs : int
        Number of training epochs
    steps_per_epoch : int
        Steps per epoch
    batch_size : int
        Batch size
    patch_size : tuple
        Training patch size (height, width)
    use_gpu : bool
        Whether to use GPU for training

    Returns
    -------
    model : StarDist2D
        Trained model
    """
    print("[INFO] Configuring StarDist model...")

    # Determine number of input channels
    n_channel = 1 if X[0].ndim == 2 else X[0].shape[-1]
    print(f"[INFO] Input channels: {n_channel}")

    # Calculate extent of objects in training data
    print("[INFO] Calculating object extents...")
    median_size = calculate_extents(Y, np.median)
    fov = np.array(patch_size)
    print(f"[INFO] Median object size: {median_size}, FOV: {fov}")

    # Configure model
    conf = Config2D(
        n_rays=n_rays,
        grid=grid,
        n_channel_in=n_channel,
        use_gpu=use_gpu and gputools_available(),
        train_epochs=epochs,
        train_steps_per_epoch=steps_per_epoch,
        train_batch_size=batch_size,
        train_patch_size=patch_size,
        train_loss_weights=(1, 0.2),  # (prob, dist) loss weights
        train_sample_cache=True,
        train_n_val_patches=val_patches,
    )

    print(conf)

    # Create model
    model = StarDist2D(conf, name=model_name, basedir=model_basedir)

    # Data augmentation
    print("[INFO] Training model...")
    augmenter = None  # Can add augmentation here if needed

    # Train
    model.train(
        X, Y,
        validation_data=(X_val, Y_val),
        augmenter=augmenter,
        seed=seed,
    )

    print("[INFO] Training complete!")
    print(f"[INFO] Model saved to: {Path(model_basedir) / model_name}")

    return model

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train StarDist model for FA segmentation")
    p.add_argument("--images_dir", type=str, required=True, help="Directory with raw training images (tiff)")
    p.add_argument("--masks_dir", type=str, required=True, help="Directory with binary masks (tiff)")
    p.add_argument("--val_stem", type=str, required=True, help="Filename stem of one whole image held out for validation")
    p.add_argument("--val_patches", type=int, default=24, help="Fixed validation patches sampled from the held-out image")
    p.add_argument("--seed", type=int, default=42, help="NumPy seed for validation-patch sampling")
    p.add_argument("--model_name", type=str, default="fa_stardist", help="Name for the trained model")
    p.add_argument("--model_basedir", type=str, default="models", help="Base directory to save model")
    p.add_argument("--sigmas", type=str, default="2.0,4.0", help="Comma-separated sigma values for multi-scale features (default: 2.0,4.0 for 7-channel output)")
    p.add_argument("--no_features", action="store_true", help="Disable multi-scale feature extraction (use raw image only)")
    p.add_argument("--n_rays", type=int, default=32, help="Number of radial directions")
    p.add_argument("--grid", type=str, default="2,2", help="Grid subsampling (e.g., '2,2')")
    p.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    p.add_argument("--steps_per_epoch", type=int, default=200, help="Steps per epoch")
    p.add_argument("--batch_size", type=int, default=4, help="Batch size")
    p.add_argument("--patch_size", type=str, default="256,256", help="Training patch size (H,W)")
    p.add_argument("--no_gpu", action="store_true", help="Disable GPU training")
    return p.parse_args()

def main() -> None:
    args = parse_args()

    # Parse list arguments
    sigmas = tuple(float(s) for s in args.sigmas.split(","))
    if any(not np.isfinite(s) or s <= 0 for s in sigmas):
        raise ValueError("Feature sigmas must be finite and positive")
    grid = tuple(int(g) for g in args.grid.split(","))
    patch_size = tuple(int(p) for p in args.patch_size.split(","))

    print("=" * 60)
    print("StarDist Training for Focal Adhesion Segmentation")
    print("=" * 60)
    print(f"Images dir: {args.images_dir}")
    print(f"Masks dir: {args.masks_dir}")
    print(f"Model name: {args.model_name}")
    print(f"Multi-scale sigmas: {sigmas}")
    print(f"Apply features: {not args.no_features}")
    print("=" * 60)

    # Load data
    images, masks = load_image_pairs(args.images_dir, args.masks_dir)

    # Preprocess
    names = [p.stem for p in sorted(Path(args.images_dir).glob("*.tif*"))]
    if names.count(args.val_stem) != 1 or len(names) < 2:
        raise ValueError(f"Expected one validation image and at least one training image; got {args.val_stem!r} in {names}")
    train_idx = [i for i, name in enumerate(names) if name != args.val_stem]
    val_idx = [i for i, name in enumerate(names) if name == args.val_stem]
    X, Y = preprocess_data(
        [images[i] for i in train_idx],
        [masks[i] for i in train_idx],
        sigmas=sigmas,
        apply_features=not args.no_features,
    )
    X_val, Y_val = preprocess_data(
        [images[i] for i in val_idx],
        [masks[i] for i in val_idx],
        sigmas=sigmas,
        apply_features=not args.no_features,
    )
    model_dir = Path(args.model_basedir) / args.model_name
    model_dir.mkdir(parents=True, exist_ok=False)
    (model_dir / "preprocessing.json").write_text(json.dumps({
        "sigmas": () if args.no_features else sigmas,
    }, indent=2) + "\n", encoding="utf-8")

    # Train
    train_model(
        X, Y,
        X_val, Y_val,
        model_name=args.model_name,
        model_basedir=args.model_basedir,
        n_rays=args.n_rays,
        grid=grid,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        batch_size=args.batch_size,
        patch_size=patch_size,
        use_gpu=not args.no_gpu,
        val_patches=args.val_patches,
        seed=args.seed,
    )

    print("\n" + "=" * 60)
    print("Training completed successfully!")
    print(f"Model saved to: {Path(args.model_basedir) / args.model_name}")
    print("=" * 60)
    print("\nTo use this model for inference, run:")
    print(f"  python main.py --input_dir <data_dir> --output_dir results \\")
    print(f"      --use_stardist --model_name {args.model_name} \\")
    print(f"      --model_basedir {args.model_basedir}")

if __name__ == "__main__":
    main()
