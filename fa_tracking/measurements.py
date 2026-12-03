"""Measurement utilities – optimized version.

Key optimization: instead of computing `labels[t] == label_id` per track
per frame (O(N_objects × H × W) per frame), we use scipy.ndimage to compute
intensity sum/mean for ALL labels in a single pass per frame (O(H × W)).
This reduces measurement time from ~3.6 s/frame → <0.1 s/frame.
"""

from __future__ import annotations
from typing import List, Dict, Any, Optional
import numpy as np
import tifffile as tiff
from scipy import ndimage

from .temporal_linking import Track


def compute_measurements(
    stack: np.ndarray,
    labels: np.ndarray,
    tracks: List[Track],
    pixel_size: float = 1.0,
    frame_rate: float = 1.0,
    exclude_outliers: bool = True,
) -> List[Dict[str, Any]]:
    """Compute measurements for each track at each time point.

    Optimized: uses scipy.ndimage for vectorized per-label statistics,
    avoiding per-object boolean mask creation.
    """
    if stack.shape != labels.shape:
        raise ValueError("stack and labels must have the same shape")

    T, Y, X = stack.shape

    # ── Step 1: group track observations by frame ────────────────────────
    # frame_obs[t] = list of (track, obs_index)
    frame_obs: List[List[tuple]] = [[] for _ in range(T)]
    speeds_cache: Dict[int, List[float]] = {}

    for tr in tracks:
        if exclude_outliers and getattr(tr, "is_outlier", False):
            continue
        n = len(tr.frames)
        if n == 0:
            continue

        # Precompute speeds for this track
        speeds = [0.0] * n
        if n > 1:
            cy = np.array([c[0] for c in tr.centroids])
            cx = np.array([c[1] for c in tr.centroids])
            dy = np.diff(cy)
            dx = np.diff(cx)
            dists = np.sqrt(dy * dy + dx * dx) * pixel_size
            frames_arr = np.array(tr.frames)
            dt = np.diff(frames_arr) / frame_rate
            dt_safe = np.where(dt > 0, dt, 1.0)
            speeds[1:] = (dists / dt_safe).tolist()
        speeds_cache[tr.track_id] = speeds

        for i, frame in enumerate(tr.frames):
            if 0 <= frame < T:
                frame_obs[frame].append((tr, i))

    # ── Step 2: process frame-by-frame with vectorized stats ─────────────
    rows: List[Dict[str, Any]] = []

    for t in range(T):
        obs_list = frame_obs[t]
        if not obs_list:
            continue

        label_frame = labels[t]
        image_frame = stack[t]

        # Collect which label IDs we need for this frame
        needed_labels = set()
        for tr, i in obs_list:
            needed_labels.add(tr.labels[i])

        if not needed_labels:
            continue

        max_label = int(label_frame.max())
        if max_label == 0:
            continue

        # Vectorized: compute area, sum, mean for ALL labels at once
        label_indices = np.arange(1, max_label + 1)

        # scipy.ndimage.sum / mean over all labels in one call
        areas = ndimage.sum(np.ones_like(image_frame), label_frame, label_indices)
        int_sums = ndimage.sum(image_frame, label_frame, label_indices)

        # Build lookup: label_id → (area, sum, mean)
        # label_indices is 1-based, so label_id k → index k-1
        area_arr = np.asarray(areas, dtype=np.float64)
        sum_arr = np.asarray(int_sums, dtype=np.float64)
        mean_arr = np.where(area_arr > 0, sum_arr / area_arr, 0.0)

        # Now emit rows
        for tr, i in obs_list:
            label_id = tr.labels[i]
            if label_id < 1 or label_id > max_label:
                continue
            idx = label_id - 1
            area_pixels = int(area_arr[idx])
            if area_pixels == 0:
                continue

            centroid = tr.centroids[i]
            speed = speeds_cache.get(tr.track_id, [0.0] * len(tr.frames))[i]
            solidity_val = tr.solidities[i] if i < len(tr.solidities) else 0.0
            orientation_val = tr.orientations[i] if i < len(tr.orientations) else 0.0
            cell_id_val = int(getattr(tr, "cell_id", -1))
            is_outlier_val = bool(getattr(tr, "is_outlier", False))

            row = {
                "track_id": tr.track_id,
                "frame": int(tr.frames[i]),
                "t": float(tr.frames[i] / frame_rate),
                "label_id": int(label_id),
                "cell_id": cell_id_val,
                "is_outlier": is_outlier_val,
                "centroid_y": float(centroid[0]),
                "centroid_x": float(centroid[1]),
                "area_pixels": area_pixels,
                "intensity_raw": float(sum_arr[idx]),
                "intensity_mean": float(mean_arr[idx]),
                "solidity": float(solidity_val),
                "orientation_rad": float(orientation_val),
                "orientation_deg": float(np.degrees(orientation_val)),
                "speed": float(speed),
            }
            rows.append(row)

    return rows


def compute_measurements_from_tiff_dir(
    tiff_files: List[str],
    labels: np.ndarray,
    tracks: List[Track],
    pixel_size: float = 1.0,
    frame_rate: float = 1.0,
    chunk_size: int = 1000,
    exclude_outliers: bool = True,
    use_tqdm: bool = False,
) -> List[Dict[str, Any]]:
    """Compute measurements by loading frames from disk in chunks.

    Optimized with the same vectorized approach as compute_measurements.
    """
    if labels.ndim != 3:
        raise ValueError("labels must be a 3D array (T, Y, X)")
    T = labels.shape[0]
    if len(tiff_files) != T:
        raise ValueError("Number of tiff files must match labels frames")

    # Group observations by frame & precompute speeds
    frame_obs: List[List[tuple]] = [[] for _ in range(T)]
    speeds_cache: Dict[int, List[float]] = {}

    for tr in tracks:
        if exclude_outliers and getattr(tr, "is_outlier", False):
            continue
        n = len(tr.frames)
        if n == 0:
            continue
        speeds = [0.0] * n
        if n > 1:
            cy = np.array([c[0] for c in tr.centroids])
            cx = np.array([c[1] for c in tr.centroids])
            dy = np.diff(cy)
            dx = np.diff(cx)
            dists = np.sqrt(dy * dy + dx * dx) * pixel_size
            frames_arr = np.array(tr.frames)
            dt = np.diff(frames_arr) / frame_rate
            dt_safe = np.where(dt > 0, dt, 1.0)
            speeds[1:] = (dists / dt_safe).tolist()
        speeds_cache[tr.track_id] = speeds
        for i, frame in enumerate(tr.frames):
            if 0 <= frame < T:
                frame_obs[frame].append((tr, i))

    rows: List[Dict[str, Any]] = []

    for start in _iter_progress(range(0, T, chunk_size), use_tqdm,
                                desc="Measuring",
                                total=(T + chunk_size - 1) // chunk_size):
        end = min(start + chunk_size, T)
        stack_chunk = np.stack([tiff.imread(tiff_files[i]) for i in range(start, end)], axis=0)

        for t in range(start, end):
            obs_list = frame_obs[t]
            if not obs_list:
                continue

            label_frame = labels[t]
            image_frame = stack_chunk[t - start].astype(np.float64)

            max_label = int(label_frame.max())
            if max_label == 0:
                continue

            label_indices = np.arange(1, max_label + 1)
            areas = np.asarray(ndimage.sum(np.ones_like(image_frame), label_frame, label_indices))
            int_sums = np.asarray(ndimage.sum(image_frame, label_frame, label_indices))
            mean_arr = np.where(areas > 0, int_sums / areas, 0.0)

            for tr, i in obs_list:
                label_id = tr.labels[i]
                if label_id < 1 or label_id > max_label:
                    continue
                idx = label_id - 1
                area_pixels = int(areas[idx])
                if area_pixels == 0:
                    continue

                centroid = tr.centroids[i]
                speed = speeds_cache.get(tr.track_id, [0.0] * len(tr.frames))[i]
                solidity_val = tr.solidities[i] if i < len(tr.solidities) else 0.0
                orientation_val = tr.orientations[i] if i < len(tr.orientations) else 0.0
                cell_id_val = int(getattr(tr, "cell_id", -1))
                is_outlier_val = bool(getattr(tr, "is_outlier", False))

                row = {
                    "track_id": tr.track_id,
                    "frame": int(t),
                    "t": float(t / frame_rate),
                    "label_id": int(label_id),
                    "cell_id": cell_id_val,
                    "is_outlier": is_outlier_val,
                    "centroid_y": float(centroid[0]),
                    "centroid_x": float(centroid[1]),
                    "area_pixels": area_pixels,
                    "intensity_raw": float(int_sums[idx]),
                    "intensity_mean": float(mean_arr[idx]),
                    "solidity": float(solidity_val),
                    "orientation_rad": float(orientation_val),
                    "orientation_deg": float(np.degrees(orientation_val)),
                    "speed": float(speed),
                }
                rows.append(row)

    return rows


def _iter_progress(iterable, use_tqdm: bool, desc: str, total: int):
    if not use_tqdm:
        return iterable
    try:
        from tqdm import tqdm
    except Exception:
        return iterable
    return tqdm(iterable, desc=desc, total=total)
