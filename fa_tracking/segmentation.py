
"""Segmentation module.

This module is designed to work with StarDist for per-frame instance segmentation,
with support for multi-scale features. Includes a simple threshold-based fallback
so the pipeline can run without a trained model.

The main entry point is `segment_stack`, which takes a 3D image stack
(T, Y, X) and returns a label stack of the same shape.
"""

from __future__ import annotations
from typing import Optional
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from skimage.filters import threshold_otsu
from skimage.measure import label

try:
    from stardist.models import StarDist2D
    from csbdeep.utils import normalize
    STARDIST_AVAILABLE = True
except ImportError:
    StarDist2D = None  # type: ignore
    normalize = None
    STARDIST_AVAILABLE = False

from .config import SegmentationConfig


def apply_multiscale_features(img: np.ndarray, sigmas=None) -> np.ndarray:
    """Apply multi-scale features matching the training pipeline.

    Features (7 channels for default sigmas=[2.0, 4.0]):
    - Original image (1 channel)
    - Laplacian of Gaussian (LoG) per sigma (2 channels)
    - Hessian eigenvalues (lambda_max, lambda_min) per sigma (4 channels)

    Parameters
    ----------
    img : np.ndarray
        2D normalized image (Y, X)
    sigmas : list of float, optional
        Sigma values for multi-scale filtering (default: [2.0, 4.0])

    Returns
    -------
    np.ndarray
        Multi-channel image (Y, X, 7) matching the training feature set
    """
    from scipy.ndimage import gaussian_filter, gaussian_laplace, sobel

    if sigmas is None:
        sigmas = [2.0, 4.0]

    features_list = [img]  # original image (1 channel)

    for sigma in sigmas:
        # Laplacian of Gaussian - blob detection
        log = gaussian_laplace(img, sigma=sigma)
        features_list.append(log)

        # Hessian eigenvalues - shape / orientation
        Ixx = gaussian_filter(sobel(sobel(img, axis=0), axis=0), sigma=sigma)
        Iyy = gaussian_filter(sobel(sobel(img, axis=1), axis=1), sigma=sigma)
        Ixy = gaussian_filter(sobel(sobel(img, axis=0), axis=1), sigma=sigma)

        tmp = np.sqrt((Ixx - Iyy) ** 2 + 4 * Ixy ** 2)
        eig_max = 0.5 * (Ixx + Iyy + tmp)
        eig_min = 0.5 * (Ixx + Iyy - tmp)
        features_list.append(eig_max)
        features_list.append(eig_min)

    return np.stack(features_list, axis=-1).astype(np.float32)

def segment_frame_simple(frame: np.ndarray) -> np.ndarray:
    """Very simple global-threshold segmentation used as a fallback.

    Returns a label image (Y, X) where each connected component has
    a unique integer label (0 = background).
    """
    if frame.ndim != 2:
        raise ValueError(f"Expected 2D frame, got shape {frame.shape}")
    thr = threshold_otsu(frame)
    mask = frame > thr
    labels = label(mask, connectivity=1)
    return labels


def _segment_simple_worker(frame: np.ndarray) -> np.ndarray:
    """Worker for parallel simple segmentation."""
    return segment_frame_simple(frame)

def segment_frame_stardist(
    frame: np.ndarray,
    model: "StarDist2D",
    prob_thresh: float,
    nms_thresh: float,
    use_multiscale: bool = False,
    apply_watershed: bool = False,
    watershed_params: Optional[dict] = None,
    sigmas: tuple[float, ...] = (2.0, 4.0),
) -> np.ndarray:
    """Run StarDist on a single 2D frame and convert to a label image.

    Parameters
    ----------
    frame : 2D or 3D numpy array
        (Y, X) for single channel or (Y, X, C) for multi-channel
    model : StarDist2D
        Pre-loaded StarDist model.
    prob_thresh, nms_thresh : float
        Standard StarDist thresholds.
    use_multiscale : bool
        If True and model expects multi-channel, apply multi-scale features.
    apply_watershed : bool
        If True, apply watershed post-processing to separate touching objects.
    watershed_params : dict, optional
        Parameters for watershed refinement (erosion_radius, gaussian_sigma, min_object_size)

    Returns
    -------
    labels : 2D numpy array (Y, X), dtype uint16
    """
    if model is None:
        raise RuntimeError("StarDist model is None. Provide a trained model or disable use_stardist.")

    # Process input based on model requirements
    n_channels = model.config.n_channel_in

    if frame.ndim == 2:
        # Single-channel input
        if n_channels > 1 and use_multiscale:
            # Apply multi-scale features
            frame = apply_multiscale_features(frame, sigmas)
            axes = 'YXC'
        elif n_channels > 1:
            # Replicate channel if model expects multi-channel
            frame = np.stack([frame] * n_channels, axis=-1)
            axes = 'YXC'
        else:
            axes = 'YX'
    else:
        # Already multi-channel
        axes = 'YXC'

    actual_channels = frame.shape[-1] if axes == 'YXC' else 1
    if actual_channels != n_channels:
        raise ValueError(f"Model expects {n_channels} channels, preprocessing produced {actual_channels}")

    # Calculate tiling for large images
    h, w = frame.shape[:2]
    n_tiles_y = max(1, h // 300)
    n_tiles_x = max(1, w // 300)

    if axes == 'YXC':
        n_tiles = (n_tiles_y, n_tiles_x, 1)
    else:
        n_tiles = (n_tiles_y, n_tiles_x)

    labels, _ = model.predict_instances(
        frame,
        axes=axes,
        prob_thresh=prob_thresh,
        nms_thresh=nms_thresh,
        n_tiles=n_tiles,
        show_tile_progress=False,
    )

    if labels.max() > np.iinfo(np.uint16).max:
        raise OverflowError("Frame has too many instances for uint16 labels")
    labels = labels.astype(np.uint16)

    # Optional watershed post-processing
    if apply_watershed:
        from .post_processing import apply_watershed_to_label_frame

        if watershed_params is None:
            watershed_params = {}

        labels = apply_watershed_to_label_frame(
            labels,
            connectivity=watershed_params.get('connectivity', 2),
            erosion_radius=watershed_params.get('erosion_radius', 1),
            gaussian_sigma=watershed_params.get('gaussian_sigma', 1.0),
            min_object_size=watershed_params.get('min_object_size', 3),
        )

    return labels

def segment_stack(
    stack: np.ndarray,
    cfg: SegmentationConfig,
    model: Optional["StarDist2D"] = None,
    verbose: bool = True,
    num_workers: int = 1,
    use_tqdm: bool = False,
    apply_watershed: bool = False,
    watershed_params: Optional[dict] = None,
) -> np.ndarray:
    """Segment a 3D or 4D stack into a label volume.

    Parameters
    ----------
    stack : np.ndarray
        3D array (T, Y, X) or 4D array (T, Y, X, C) for multi-channel
    cfg : SegmentationConfig
        Segmentation configuration.
    model : StarDist2D or None
        If cfg.use_stardist is True, a valid model must be provided.
    verbose : bool
        Print progress information.
    num_workers : int
        Number of worker processes for simple segmentation.
    use_tqdm : bool
        Show a tqdm progress bar (requires tqdm).
    apply_watershed : bool
        If True, apply watershed post-processing to separate touching objects.
    watershed_params : dict, optional
        Parameters for watershed refinement (erosion_radius, gaussian_sigma, min_object_size)

    Returns
    -------
    labels : np.ndarray
        3D integer array (T, Y, X), label image per frame.
    """
    if stack.ndim == 3:
        T, Y, X = stack.shape
    elif stack.ndim == 4:
        T, Y, X, C = stack.shape
    else:
        raise ValueError(f"Expected 3D (T,Y,X) or 4D (T,Y,X,C) stack, got shape {stack.shape}")

    labels = np.zeros((T, Y, X), dtype=np.uint16)

    if cfg.use_stardist:
        for t in _iter_progress(range(T), use_tqdm, desc="Segmenting", total=T):
            frame = stack[t]

            # Normalize if using StarDist
            if normalize is not None and frame.ndim == 2:
                frame = normalize(frame, 1, 99.8, axis=(0, 1))

            if model is None:
                raise RuntimeError("SegmentationConfig.use_stardist is True but no model was provided.")
            labels[t] = segment_frame_stardist(
                frame, model,
                prob_thresh=cfg.prob_thresh,
                nms_thresh=cfg.nms_thresh,
                use_multiscale=cfg.use_multiscale,
                apply_watershed=apply_watershed,
                watershed_params=watershed_params,
                sigmas=cfg.sigmas,
            )
            if verbose and not use_tqdm and (t + 1) % 100 == 0:
                print(f"    Segmented frame {t+1}/{T}")
    else:
        if num_workers > 1:
            try:
                with ThreadPoolExecutor(max_workers=num_workers) as ex:
                    results = ex.map(_segment_simple_worker, list(stack))
                    for t, lab in enumerate(_iter_progress(results, use_tqdm, desc="Segmenting", total=T)):
                        labels[t] = lab.astype(np.uint16)
                        if verbose and not use_tqdm and (t + 1) % 100 == 0:
                            print(f"    Segmented frame {t+1}/{T}")
            except Exception as exc:
                if verbose:
                    print(f"[WARN] Parallel segmentation failed ({exc}); falling back to sequential.")
                for t in _iter_progress(range(T), use_tqdm, desc="Segmenting", total=T):
                    labels[t] = segment_frame_simple(stack[t]).astype(np.uint16)
                    if verbose and not use_tqdm and (t + 1) % 100 == 0:
                        print(f"    Segmented frame {t+1}/{T}")
        else:
            for t in _iter_progress(range(T), use_tqdm, desc="Segmenting", total=T):
                labels[t] = segment_frame_simple(stack[t]).astype(np.uint16)
                if verbose and not use_tqdm and (t + 1) % 100 == 0:
                    print(f"    Segmented frame {t+1}/{T}")

    return labels


def _iter_progress(iterable, use_tqdm: bool, desc: str, total: Optional[int] = None):
    if not use_tqdm:
        return iterable
    try:
        from tqdm import tqdm
    except Exception:
        return iterable
    return tqdm(iterable, desc=desc, total=total)


def load_stardist_model(
    model_name: str,
    basedir: str = "models",
) -> "StarDist2D":
    """Load a StarDist model.

    Parameters
    ----------
    model_name : str
        Name of the model directory
    basedir : str
        Base directory containing model folders

    Returns
    -------
    StarDist2D
        Loaded model
    """
    if not STARDIST_AVAILABLE:
        raise RuntimeError("StarDist is not installed. Install with: pip install stardist")

    return StarDist2D(None, name=model_name, basedir=basedir)
