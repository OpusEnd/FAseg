#!/usr/bin/env python3
"""Apply watershed refinement to label sequence."""

import argparse
from pathlib import Path
import numpy as np
import tifffile as tiff
from concurrent.futures import ThreadPoolExecutor, as_completed
import glob

from fa_tracking.post_processing import (
    apply_watershed_to_label_frame,
    relabel_contiguous,
)


def _iter_progress(iterable, use_tqdm: bool, desc: str, total: int = None):
    """Helper for conditional tqdm progress bars."""
    if not use_tqdm:
        return iterable
    try:
        from tqdm import tqdm
    except Exception:
        return iterable
    return tqdm(iterable, desc=desc, total=total)


def _refine_label_frame_worker(args_tuple):
    """Worker to refine a single label frame using watershed."""
    frame_idx, input_path, output_path, kwargs = args_tuple

    # Read label frame
    label_frame = tiff.imread(input_path).astype(np.uint16)

    # Apply watershed refinement
    refined = apply_watershed_to_label_frame(
        label_frame,
        connectivity=kwargs.get('connectivity', 2),
        erosion_radius=kwargs.get('erosion_radius', 1),
        gaussian_sigma=kwargs.get('gaussian_sigma', 1.0),
        min_object_size=kwargs.get('min_object_size', 3),
    )

    # Relabel contiguously
    refined = relabel_contiguous(refined)

    # Save refined frame (no compression to avoid imagecodecs dependency)
    tiff.imwrite(output_path, refined, compression=None)

    return frame_idx, refined.max()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Refine labels using watershed algorithm")
    p.add_argument("--input_dir", type=str, required=True, help="Directory containing label TIFF sequence")
    p.add_argument("--output_dir", type=str, required=True, help="Directory for refined labels")
    p.add_argument("--erosion_radius", type=int, default=1, help="Erosion radius for separation")
    p.add_argument("--gaussian_sigma", type=float, default=1.0, help="Gaussian sigma for distance smoothing")
    p.add_argument("--min_object_size", type=int, default=3, help="Minimum object size to retain")
    p.add_argument("--workers", type=int, default=4, help="Number of parallel workers")
    p.add_argument("--use_tqdm", action="store_true", help="Show tqdm progress bars")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get list of label files
    label_files = sorted(glob.glob(str(input_dir / "*.tif")))
    if not label_files:
        raise FileNotFoundError(f"No TIFF files found in {input_dir}")

    T = len(label_files)
    print(f"[INFO] Found {T} label frames")
    print(f"[INFO] Output directory: {output_dir}")

    # Prepare refinement kwargs
    refine_kwargs = {
        'connectivity': 2,
        'erosion_radius': args.erosion_radius,
        'gaussian_sigma': args.gaussian_sigma,
        'min_object_size': args.min_object_size,
    }

    print(f"[INFO] Refinement parameters:")
    for key, val in refine_kwargs.items():
        if key != 'connectivity':
            print(f"  {key}: {val}")

    # Process frames in parallel
    print("[INFO] Refining labels with watershed...")
    tasks = [
        (i, label_files[i], output_dir / f"frame_{i:06d}.tif", refine_kwargs)
        for i in range(T)
    ]

    max_objects_per_frame = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for frame_idx, max_obj in _iter_progress(
            executor.map(_refine_label_frame_worker, tasks, timeout=None),
            args.use_tqdm,
            desc="Refining frames",
            total=T
        ):
            max_objects_per_frame = max(max_objects_per_frame, max_obj)

    print(f"[INFO] Done! Refined labels saved to: {output_dir}")
    print(f"  - Total frames: {T}")
    print(f"  - Max objects per frame: {max_objects_per_frame}")


if __name__ == "__main__":
    main()
