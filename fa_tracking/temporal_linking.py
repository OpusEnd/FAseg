"""Temporal linking of segmented objects into tracks.

This module provides optimized temporal linking using:
1. Hungarian algorithm (scipy.optimize.linear_sum_assignment) for optimal matching
2. Centroid-based pre-filtering to avoid unnecessary IoU computations
3. Intensity tracking support

The label stack is assumed to be (T, Y, X), where each frame has labels
0..N_t (0 = background, 1..N_t = objects).
"""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Tuple, Optional
import os

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from skimage.measure import regionprops

from .config import LinkingConfig


@dataclass
class Track:
    """A track representing a single object across multiple frames."""
    track_id: int
    frames: List[int] = field(default_factory=list)
    labels: List[int] = field(default_factory=list)
    centroids: List[Tuple[float, float]] = field(default_factory=list)
    areas: List[float] = field(default_factory=list)
    intensities: List[float] = field(default_factory=list)  # Total intensity
    mean_intensities: List[float] = field(default_factory=list)  # Mean intensity
    solidities: List[float] = field(default_factory=list)  # Convex hull fill ratio
    orientations: List[float] = field(default_factory=list)  # Major axis angle (radians)
    cell_id: int = -1
    is_outlier: bool = False

    def add_observation(
        self,
        frame: int,
        label_id: int,
        centroid: Tuple[float, float],
        area: float,
        intensity: float = 0.0,
        mean_intensity: float = 0.0,
        solidity: float = 0.0,
        orientation: float = 0.0,
    ) -> None:
        """Add an observation to this track."""
        self.frames.append(frame)
        self.labels.append(label_id)
        self.centroids.append(tuple(centroid))
        self.areas.append(float(area))
        self.intensities.append(float(intensity))
        self.mean_intensities.append(float(mean_intensity))
        self.solidities.append(float(solidity))
        self.orientations.append(float(orientation))

    def to_serializable(self) -> Dict:
        """Convert to a JSON-serializable dictionary."""
        return asdict(self)

    @property
    def duration(self) -> int:
        """Return the number of frames this track spans."""
        return len(self.frames)


@dataclass
class ObjectInfo:
    """Information about a single object in a frame."""
    label_id: int
    centroid: Tuple[float, float]
    area: float
    bbox: Tuple[int, int, int, int]  # (min_row, min_col, max_row, max_col)
    intensity: float = 0.0
    mean_intensity: float = 0.0
    solidity: float = 0.0  # area / convex_hull_area
    orientation: float = 0.0  # major axis angle in radians (-pi/2 to pi/2)


_PROCESS_LABELS = None
_PROCESS_IMAGES = None


def _init_extract_process_worker(
    labels_path: str,
    labels_shape: Tuple[int, int, int],
    labels_dtype: str,
    images_path: Optional[str],
    images_shape: Optional[Tuple[int, int, int]],
    images_dtype: Optional[str],
) -> None:
    """Initialize per-process memmap handles for object extraction."""
    global _PROCESS_LABELS, _PROCESS_IMAGES
    _PROCESS_LABELS = np.memmap(
        labels_path,
        dtype=np.dtype(labels_dtype),
        mode="r",
        shape=tuple(labels_shape),
    )
    if images_path and images_shape and images_dtype:
        _PROCESS_IMAGES = np.memmap(
            images_path,
            dtype=np.dtype(images_dtype),
            mode="r",
            shape=tuple(images_shape),
        )
    else:
        _PROCESS_IMAGES = None


def _extract_worker_from_memmap(frame_idx: int):
    """Extract objects from one frame using process-local memmaps."""
    label_frame = _PROCESS_LABELS[frame_idx]
    intensity_frame = _PROCESS_IMAGES[frame_idx] if _PROCESS_IMAGES is not None else None
    return frame_idx, extract_objects(label_frame, intensity_frame, compute_solidity=False)

def _estimate_eps(centroids: np.ndarray) -> float:
    """Estimate a clustering radius from nearest-neighbor distances."""
    if centroids.shape[0] < 2:
        return 0.0
    dist = cdist(centroids, centroids)
    np.fill_diagonal(dist, np.inf)
    nn = np.min(dist, axis=1)
    nn = nn[np.isfinite(nn)]
    if nn.size == 0:
        return 0.0
    return float(np.median(nn) * 2.5)


def _dbscan_labels(centroids: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    """Simple DBSCAN labeling without external dependencies."""
    n = centroids.shape[0]
    if n == 0:
        return np.array([], dtype=int)
    if eps <= 0:
        return np.zeros(n, dtype=int)

    dist = cdist(centroids, centroids)
    labels = np.full(n, -1, dtype=int)
    visited = np.zeros(n, dtype=bool)
    cluster_id = 0

    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        neighbors = np.where(dist[i] <= eps)[0].tolist()
        if len(neighbors) < min_samples:
            labels[i] = -1
            continue
        labels[i] = cluster_id
        seeds = neighbors
        while seeds:
            j = seeds.pop()
            if not visited[j]:
                visited[j] = True
                neighbors_j = np.where(dist[j] <= eps)[0].tolist()
                if len(neighbors_j) >= min_samples:
                    for n_idx in neighbors_j:
                        if n_idx not in seeds:
                            seeds.append(n_idx)
            if labels[j] == -1:
                labels[j] = cluster_id
        cluster_id += 1

    return labels


def _assign_to_cell(
    centroid: Tuple[float, float],
    cell_centers: Optional[np.ndarray],
    max_dist: Optional[float],
) -> Tuple[int, bool]:
    """Assign a centroid to the nearest cell center with optional outlier cutoff."""
    if cell_centers is None or cell_centers.size == 0:
        return -1, True
    dists = cdist(np.array([centroid]), cell_centers)[0]
    idx = int(np.argmin(dists))
    if max_dist is not None and dists[idx] > max_dist:
        return -1, True
    return idx + 1, False


def extract_objects(
    label_img: np.ndarray,
    intensity_img: Optional[np.ndarray] = None,
    compute_solidity: bool = True,
) -> List[ObjectInfo]:
    """Extract object info efficiently using regionprops.

    Parameters
    ----------
    label_img : np.ndarray
        Label image (Y, X)
    intensity_img : np.ndarray, optional
        Intensity image for measuring total/mean intensity
    compute_solidity : bool
        If True, compute solidity (requires convex hull – expensive).
        Set False for linking where solidity is not used in decisions.

    Returns
    -------
    List[ObjectInfo]
        List of objects with their properties
    """
    objects = []
    if label_img.max() == 0:
        return objects

    for prop in regionprops(label_img, intensity_image=intensity_img):
        if intensity_img is not None:
            total_intensity = float(prop.intensity_image.sum())
            mean_intensity = float(prop.intensity_mean)
        else:
            total_intensity = 0.0
            mean_intensity = 0.0

        if compute_solidity and prop.area >= 3:
            try:
                solidity_val = float(prop.solidity)
            except Exception:
                solidity_val = 0.0
        else:
            solidity_val = 0.0

        obj = ObjectInfo(
            label_id=int(prop.label),
            centroid=(prop.centroid[0], prop.centroid[1]),
            area=float(prop.area),
            bbox=prop.bbox,
            intensity=total_intensity,
            mean_intensity=mean_intensity,
            solidity=solidity_val,
            orientation=float(prop.orientation),
        )
        objects.append(obj)
    return objects


def compute_iou_matrix_fast(
    label_curr: np.ndarray,
    label_next: np.ndarray,
    objs_curr: List[ObjectInfo],
    objs_next: List[ObjectInfo],
) -> Dict[Tuple[int, int], float]:
    """Compute IoU for ALL overlapping label pairs using label co-occurrence.

    Instead of O(N^2) pairwise comparisons, this scans the image ONCE and
    builds a sparse overlap matrix.  Runtime is O(H*W + K) where K is the
    number of overlapping pairs (usually << N^2).

    Returns
    -------
    iou_dict : dict[(label_curr, label_next)] -> float
    """
    # Build area lookups
    area_curr = {obj.label_id: obj.area for obj in objs_curr}
    area_next = {obj.label_id: obj.area for obj in objs_next}

    # Both labels > 0 in the same pixel → overlap
    mask = (label_curr > 0) & (label_next > 0)
    if not np.any(mask):
        return {}

    lc = label_curr[mask]
    ln = label_next[mask]

    # Count co-occurrences using a flat key  (fast vectorized)
    max_next = int(label_next.max()) + 1
    keys = lc.astype(np.int64) * max_next + ln.astype(np.int64)
    unique_keys, counts = np.unique(keys, return_counts=True)

    iou_dict: Dict[Tuple[int, int], float] = {}
    for key, inter in zip(unique_keys, counts):
        lid_c = int(key // max_next)
        lid_n = int(key % max_next)
        ac = area_curr.get(lid_c, 0)
        an = area_next.get(lid_n, 0)
        union = ac + an - inter
        if union > 0:
            iou_dict[(lid_c, lid_n)] = float(inter) / union
    return iou_dict


def link_frames_hungarian(
    label_curr: np.ndarray,
    label_next: np.ndarray,
    objs_curr: List[ObjectInfo],
    objs_next: List[ObjectInfo],
    max_dist: float,
    iou_thresh: float,
) -> Dict[int, int]:
    """Link objects between two frames using Hungarian algorithm.

    Optimized: uses vectorized IoU via label co-occurrence matrix
    instead of per-pair bounding-box IoU computation.
    """
    if not objs_curr or not objs_next:
        return {}

    n_curr = len(objs_curr)
    n_next = len(objs_next)

    # Centroid distance matrix (vectorized)
    centroids_curr = np.array([obj.centroid for obj in objs_curr])
    centroids_next = np.array([obj.centroid for obj in objs_next])
    dist_matrix = cdist(centroids_curr, centroids_next)

    # Batch IoU for ALL overlapping pairs in one image scan
    iou_dict = compute_iou_matrix_fast(label_curr, label_next, objs_curr, objs_next)

    # Build index maps: label_id -> list index
    curr_id_to_idx = {obj.label_id: i for i, obj in enumerate(objs_curr)}
    next_id_to_idx = {obj.label_id: j for j, obj in enumerate(objs_next)}

    # Build cost matrix
    INF_COST = 1e6
    cost_matrix = np.full((n_curr, n_next), INF_COST)

    # Only fill entries that have IoU >= threshold AND dist <= max_dist
    for (lid_c, lid_n), iou_val in iou_dict.items():
        if iou_val < iou_thresh:
            continue
        i = curr_id_to_idx.get(lid_c)
        j = next_id_to_idx.get(lid_n)
        if i is None or j is None:
            continue
        if dist_matrix[i, j] > max_dist:
            continue
        cost_matrix[i, j] = dist_matrix[i, j] - iou_val * 10

    # Solve assignment
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    matches = {}
    for i, j in zip(row_ind, col_ind):
        if cost_matrix[i, j] < INF_COST:
            matches[objs_curr[i].label_id] = objs_next[j].label_id

    return matches


def link_labels(
    labels: np.ndarray,
    cfg: Optional[LinkingConfig] = None,
    images: Optional[np.ndarray] = None,
    iou_thresh: Optional[float] = None,
    max_displacement: Optional[float] = None,
    assign_cells: bool = True,
    cell_eps: Optional[float] = None,
    cell_min_samples: int = 5,
    cell_outlier_factor: float = 3.0,
    use_tqdm: bool = False,
    num_workers: int = 0,
    extraction_backend: str = "auto",
    verbose: bool = True,
) -> List[Track]:
    """Link labels across frames into tracks using Hungarian algorithm.

    Parameters
    ----------
    labels : np.ndarray
        3D int array (T, Y, X), label image per frame.
    cfg : LinkingConfig, optional
        Configuration object (used if iou_thresh/max_displacement not provided)
    images : np.ndarray, optional
        3D intensity images (T, Y, X) for intensity measurements
    iou_thresh : float, optional
        IoU threshold for matching (overrides cfg)
    max_displacement : float, optional
        Maximum centroid displacement (overrides cfg)
    assign_cells : bool
        Whether to assign tracks to cells based on first-frame FA distribution
    cell_eps : float, optional
        Clustering radius for FA-based cell assignment (auto if None)
    cell_min_samples : int
        Minimum samples for a core cluster in DBSCAN
    cell_outlier_factor : float
        Multiplier on clustering radius to reject outliers in later frames
    use_tqdm : bool
        Show a tqdm progress bar (requires tqdm).
    num_workers : int
        Number of workers for parallel object extraction (0 = serial).
    verbose : bool
        Whether to print progress information.

    Returns
    -------
    tracks : List[Track]
        List of track objects with per-frame properties including intensity.
    """
    if labels.ndim != 3:
        raise ValueError(f"Expected 3D labels (T, Y, X), got shape {labels.shape}")

    # Handle configuration
    if cfg is None:
        cfg = LinkingConfig()

    _iou_thresh = iou_thresh if iou_thresh is not None else cfg.iou_thresh
    _max_disp = max_displacement if max_displacement is not None else cfg.max_displacement

    T, Y, X = labels.shape

    # Check images shape if provided
    if images is not None:
        if images.shape != labels.shape:
            raise ValueError(f"Images shape {images.shape} doesn't match labels shape {labels.shape}")
        if verbose:
            print(f"  Intensity images provided - will compute intensity measurements")

    # Extract all objects
    if verbose:
        print(f"  Extracting objects from {T} frames...")

    # Prepare parallel extraction if num_workers > 1
    if num_workers > 1:
        frame_objects: List[List[ObjectInfo]] = [None] * T

        backend = (extraction_backend or "auto").lower()
        if backend not in {"auto", "thread", "process"}:
            raise ValueError(f"Invalid extraction_backend: {extraction_backend}")

        labels_path = getattr(labels, "filename", None)
        images_path = getattr(images, "filename", None) if images is not None else None
        can_use_process = labels_path is not None and (images is None or images_path is not None)

        if backend == "auto":
            backend = "process" if can_use_process else "thread"
        elif backend == "process" and not can_use_process:
            if verbose:
                print("  [WARN] process backend requires memmap-backed arrays; fallback to thread backend")
            backend = "thread"

        if backend == "process":
            if verbose:
                print(f"  Extract backend: process ({num_workers} workers)")

            labels_shape = tuple(labels.shape)
            labels_dtype = str(labels.dtype)
            images_shape = tuple(images.shape) if images is not None else None
            images_dtype = str(images.dtype) if images is not None else None
            images_path_str = str(images_path) if images_path is not None else None

            with ProcessPoolExecutor(
                max_workers=num_workers,
                initializer=_init_extract_process_worker,
                initargs=(
                    str(labels_path),
                    labels_shape,
                    labels_dtype,
                    images_path_str,
                    images_shape,
                    images_dtype,
                ),
            ) as executor:
                for i, (t, objs) in enumerate(_iter_progress(
                    executor.map(_extract_worker_from_memmap, range(T), chunksize=16),
                    use_tqdm,
                    desc="Extracting objects",
                    total=T,
                ), start=1):
                    frame_objects[t] = objs
                    if verbose and not use_tqdm and (i % 200 == 0 or i == T):
                        print(f"    Extracted {i}/{T} frames", flush=True)
        else:
            if verbose:
                print(f"  Extract backend: thread ({num_workers} workers)")

            def _extract_worker(task_args):
                t, label_frame, intensity_frame = task_args
                return t, extract_objects(label_frame, intensity_frame, compute_solidity=False)

            # Use lazy task iterator to avoid heavy upfront list materialization.
            tasks = (
                (t, labels[t], images[t] if images is not None else None)
                for t in range(T)
            )

            with ThreadPoolExecutor(max_workers=num_workers) as executor:
                for i, (t, objs) in enumerate(_iter_progress(
                    executor.map(_extract_worker, tasks),
                    use_tqdm,
                    desc="Extracting objects",
                    total=T,
                ), start=1):
                    frame_objects[t] = objs
                    if verbose and not use_tqdm and (i % 200 == 0 or i == T):
                        print(f"    Extracted {i}/{T} frames", flush=True)
    else:
        # Serial object extraction (skip solidity for speed – not used in matching)
        frame_objects: List[List[ObjectInfo]] = []
        for t in _iter_progress(range(T), use_tqdm, desc="Extracting objects", total=T):
            intensity_img = images[t] if images is not None else None
            frame_objects.append(extract_objects(labels[t], intensity_img, compute_solidity=False))
            if verbose and not use_tqdm and (t + 1) % 200 == 0:
                print(f"    Frame {t+1}/{T}")

    # Assign FAs to cells using first-frame spatial clustering
    cell_centers: Optional[np.ndarray] = None
    label_to_cell: Dict[int, int] = {}
    cluster_eps = None
    if assign_cells and frame_objects and frame_objects[0]:
        centroids0 = np.array([obj.centroid for obj in frame_objects[0]])
        if centroids0.shape[0] >= max(3, cell_min_samples):
            cluster_eps = cell_eps if cell_eps is not None else _estimate_eps(centroids0)
            labels0 = _dbscan_labels(centroids0, cluster_eps, cell_min_samples)
        else:
            labels0 = np.zeros(centroids0.shape[0], dtype=int)
            cluster_eps = cell_eps if cell_eps is not None else 0.0

        valid = labels0 >= 0
        if np.any(valid):
            unique = sorted(set(labels0[valid].tolist()))
            remap = {old: i + 1 for i, old in enumerate(unique)}
            labels0 = np.array([remap.get(l, -1) for l in labels0], dtype=int)
            centers = []
            for cid in range(1, len(unique) + 1):
                pts = centroids0[labels0 == cid]
                centers.append(pts.mean(axis=0))
            cell_centers = np.array(centers, dtype=float)
            for obj, cid in zip(frame_objects[0], labels0):
                if cid != -1:
                    label_to_cell[obj.label_id] = int(cid)

    # Track management
    tracks: List[Track] = []
    next_track_id = 1

    # Map from label_id to track for current frame
    active_tracks: Dict[int, Track] = {}

    # Initialize tracks from first frame
    for obj in frame_objects[0]:
        tr = Track(track_id=next_track_id)
        tr.add_observation(0, obj.label_id, obj.centroid, obj.area,
                          obj.intensity, obj.mean_intensity,
                          obj.solidity, obj.orientation)
        if assign_cells:
            tr.cell_id = label_to_cell.get(obj.label_id, -1)
            tr.is_outlier = tr.cell_id == -1
        tracks.append(tr)
        active_tracks[obj.label_id] = tr
        next_track_id += 1

    # Link frame by frame
    if verbose:
        print(f"  Linking across {T-1} frame transitions...")
    for t in _iter_progress(range(T - 1), use_tqdm, desc="Linking", total=T - 1):
        if verbose and not use_tqdm and (t + 1) % 200 == 0:
            print(f"    Frame {t+1}/{T-1}")

        objs_curr = frame_objects[t]
        objs_next = frame_objects[t + 1]

        if not objs_curr or not objs_next:
            # No objects to link, start new tracks for next frame
            new_active = {}
            for obj in objs_next:
                tr = Track(track_id=next_track_id)
                tr.add_observation(t + 1, obj.label_id, obj.centroid, obj.area,
                                  obj.intensity, obj.mean_intensity,
                                  obj.solidity, obj.orientation)
                if assign_cells:
                    max_dist = None
                    if cluster_eps is not None and cluster_eps > 0:
                        max_dist = cluster_eps * cell_outlier_factor
                    tr.cell_id, tr.is_outlier = _assign_to_cell(obj.centroid, cell_centers, max_dist)
                tracks.append(tr)
                new_active[obj.label_id] = tr
                next_track_id += 1
            active_tracks = new_active
            continue

        # Get matches using Hungarian algorithm
        matches = link_frames_hungarian(
            labels[t], labels[t + 1],
            objs_curr, objs_next,
            _max_disp, _iou_thresh,
        )

        # Update tracks
        new_active: Dict[int, Track] = {}
        matched_next = set(matches.values())

        # Build dict for O(1) lookup instead of O(n) linear scan
        next_obj_map = {obj.label_id: obj for obj in objs_next}

        for curr_label, next_label in matches.items():
            if curr_label in active_tracks:
                # Extend existing track
                tr = active_tracks[curr_label]
                next_obj = next_obj_map.get(next_label)
                if next_obj:
                    tr.add_observation(t + 1, next_label, next_obj.centroid, next_obj.area,
                                      next_obj.intensity, next_obj.mean_intensity,
                                      next_obj.solidity, next_obj.orientation)
                    new_active[next_label] = tr

        # Start new tracks for unmatched objects in next frame
        for obj in objs_next:
            if obj.label_id not in matched_next:
                tr = Track(track_id=next_track_id)
                tr.add_observation(t + 1, obj.label_id, obj.centroid, obj.area,
                                  obj.intensity, obj.mean_intensity,
                                  obj.solidity, obj.orientation)
                if assign_cells:
                    max_dist = None
                    if cluster_eps is not None and cluster_eps > 0:
                        max_dist = cluster_eps * cell_outlier_factor
                    tr.cell_id, tr.is_outlier = _assign_to_cell(obj.centroid, cell_centers, max_dist)
                tracks.append(tr)
                new_active[obj.label_id] = tr
                next_track_id += 1

        active_tracks = new_active

    return tracks


def _compute_solidity_for_frame(label_frame: np.ndarray) -> Dict[int, float]:
    """Compute solidity for all labels in a single frame (picklable worker)."""
    from skimage.measure import regionprops as _rp
    sol_map: Dict[int, float] = {}
    for prop in _rp(label_frame):
        if prop.area >= 3:
            try:
                sol_map[prop.label] = float(prop.solidity)
            except Exception:
                sol_map[prop.label] = 0.0
    return sol_map


def fill_track_solidity(
    labels: np.ndarray,
    tracks: List[Track],
    num_workers: int = 16,
    verbose: bool = False,
) -> None:
    """Fill in solidity values for tracked observations (post-linking).

    Uses multiprocessing to parallelize convex hull computation across frames.
    """
    from concurrent.futures import ProcessPoolExecutor
    T = labels.shape[0]

    # Group (track, obs_index) by frame
    frame_obs: Dict[int, List[Tuple[Track, int]]] = {}
    for tr in tracks:
        for i, (fr, lid) in enumerate(zip(tr.frames, tr.labels)):
            frame_obs.setdefault(fr, []).append((tr, i))

    frames_needed = sorted(frame_obs.keys())
    n_obs = sum(len(v) for v in frame_obs.values())
    if verbose:
        print(f"  Computing solidity for {len(frames_needed)} frames "
              f"({n_obs} observations) using {num_workers} workers ...")

    if num_workers > 1 and len(frames_needed) > 1:
        # Parallel: submit all frames to process pool
        label_frames = [labels[t] for t in frames_needed]
        with ProcessPoolExecutor(max_workers=num_workers) as pool:
            sol_maps = list(pool.map(_compute_solidity_for_frame, label_frames))
        for t, sol_map in zip(frames_needed, sol_maps):
            for tr, i in frame_obs[t]:
                tr.solidities[i] = sol_map.get(tr.labels[i], 0.0)
    else:
        # Serial fallback
        for t in frames_needed:
            sol_map = _compute_solidity_for_frame(labels[t])
            for tr, i in frame_obs[t]:
                tr.solidities[i] = sol_map.get(tr.labels[i], 0.0)


def _iter_progress(iterable, use_tqdm: bool, desc: str, total: Optional[int] = None):
    if not use_tqdm:
        return iterable
    try:
        from tqdm import tqdm
    except Exception:
        return iterable
    return tqdm(iterable, desc=desc, total=total)


# Keep backward compatibility with old API
def _compute_objects_for_frame(label_img: np.ndarray) -> Dict[int, Dict]:
    """Legacy function for backward compatibility."""
    objs: Dict[int, Dict] = {}
    for obj in extract_objects(label_img):
        objs[obj.label_id] = {
            "centroid": obj.centroid,
            "area": obj.area,
        }
    return objs
