
"""I/O utilities for loading/saving image stacks, labels, tracks, and measurements."""

from __future__ import annotations
import json
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import tifffile as tiff
import csv

from .temporal_linking import Track

def load_stack_from_npy(path: str) -> np.ndarray:
    """Load a 3D image stack (T, Y, X) from a .npy file."""
    arr = np.load(path)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array (T, Y, X), got shape {arr.shape}")
    return arr

def load_stack_from_tiff_dir(dir_path: str) -> np.ndarray:
    """Load a 3D stack (T, Y, X) from a directory of tiff images (sorted by filename)."""
    import os
    from glob import glob
    dir_path = str(dir_path)
    tiff_files = sorted(glob(os.path.join(dir_path, '*.tif*')))
    if not tiff_files:
        raise FileNotFoundError(f"No tiff images found in directory: {dir_path}")
    frames = [tiff.imread(f) for f in tiff_files]
    arr = np.stack(frames, axis=0)
    if arr.ndim != 3:
        raise ValueError(f"Expected stacked array to be 3D (T, Y, X), got shape {arr.shape}")
    return arr


def list_tiff_files(dir_path: str) -> List[str]:
    """List tiff images in a directory (sorted by filename)."""
    import os
    from glob import glob
    dir_path = str(dir_path)
    tiff_files = sorted(glob(os.path.join(dir_path, "*.tif*")))
    if not tiff_files:
        raise FileNotFoundError(f"No tiff images found in directory: {dir_path}")
    return tiff_files


def load_frames_from_tiff_files(tiff_files: List[str]) -> np.ndarray:
    """Load a stack (T, Y, X) from a list of tiff file paths."""
    frames = [tiff.imread(f) for f in tiff_files]
    arr = np.stack(frames, axis=0)
    if arr.ndim != 3:
        raise ValueError(f"Expected stacked array to be 3D (T, Y, X), got shape {arr.shape}")
    return arr

def save_labels_npy(labels: np.ndarray, out_path: str) -> None:
    out_path = str(out_path)
    np.save(out_path, labels)

def save_labels_tiff(labels: np.ndarray, out_path: str) -> None:
    """Save label volume as a multi-page TIFF (T, Y, X)."""
    out_path = str(out_path)
    # Use uint16 for ImageJ compatibility
    tiff.imwrite(out_path, labels.astype(np.uint16), imagej=True)


def save_labels_tiff_sequence(labels: np.ndarray, out_dir: str, start_index: int = 0) -> None:
    """Save label volume as a uint16 TIFF sequence (one file per frame)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(labels.shape[0]):
        frame = labels[i].astype(np.uint16, copy=False)
        out_path = out_dir / f"labels_{start_index + i:05d}.tif"
        tiff.imwrite(out_path, frame)


def save_label_frames_to_dir(labels_chunk: np.ndarray, out_dir: str, start_index: int) -> None:
    """Save a labels chunk as a uint16 TIFF sequence starting at start_index."""
    save_labels_tiff_sequence(labels_chunk, out_dir, start_index=start_index)

def save_tracks_json(tracks: List[Track], out_path: str) -> None:
    """Save tracks to a JSON file (simple, human-readable format)."""
    out_path = Path(out_path)
    serializable = [track.to_serializable() for track in tracks]
    out_path.write_text(json.dumps(serializable, indent=2))

def save_measurements_csv(rows: List[Dict[str, Any]], out_path: str) -> None:
    """Save per-frame per-track measurements to CSV.

    Each row in `rows` should be a dict with the same keys.
    """
    if not rows:
        return
    out_path = Path(out_path)
    fieldnames = list(rows[0].keys())
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
