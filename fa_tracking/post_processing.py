"""Post-processing for label refinement using watershed algorithm.

This module provides methods to separate over-connected objects using:
1. Distance transform
2. Watershed algorithm
3. Morphological operations
"""

from __future__ import annotations
from typing import Optional, List, Tuple
import numpy as np
from scipy import ndimage
from skimage.segmentation import watershed
from skimage.morphology import erosion, dilation, binary_erosion, binary_dilation
from skimage.filters import gaussian


def apply_watershed_to_label_frame(
    label_frame: np.ndarray,
    connectivity: int = 2,
    erosion_radius: int = 1,
    gaussian_sigma: float = 1.0,
    min_object_size: int = 3,
) -> np.ndarray:
    """Apply watershed algorithm to separate over-connected objects in a single frame.

    Parameters
    ----------
    label_frame : np.ndarray
        2D label image (0 = background, >0 = object label)
    connectivity : int
        Connectivity for watershed (1, 2). Default 2.
    erosion_radius : int
        Radius for morphological erosion before distance transform.
    gaussian_sigma : float
        Sigma for Gaussian smoothing of distance transform.
    min_object_size : int
        Minimum object size to retain after watershed.

    Returns
    -------
    refined_labels : np.ndarray
        Refined label image after watershed processing
    """
    if label_frame.max() == 0:
        # No objects in frame
        return label_frame.astype(np.uint16)

    # Binary mask of all objects
    binary = label_frame > 0

    # Optional morphological erosion to separate touching objects
    if erosion_radius > 0:
        binary = binary_erosion(binary, footprint=np.ones((2*erosion_radius+1, 2*erosion_radius+1)))

    # Distance transform
    distance = ndimage.distance_transform_edt(binary)

    # Smooth distance to reduce noise
    if gaussian_sigma > 0:
        distance = gaussian(distance, sigma=gaussian_sigma)

    # Use original labels as markers for watershed
    # This ensures objects stay within their original boundaries
    markers = label_frame.copy()
    markers[~binary] = 0

    # Apply watershed
    try:
        refined = watershed(
            -distance,  # Negative for watershed to find minima
            markers=markers,
            connectivity=connectivity,
            compactness=0.0
        )
    except Exception:
        # Fallback if watershed fails
        refined = label_frame.copy()

    # Remove small spurious labels
    if min_object_size > 1:
        refined = _remove_small_objects(refined, min_object_size)

    return refined.astype(np.uint16)


def _remove_small_objects(
    label_img: np.ndarray,
    min_size: int,
) -> np.ndarray:
    """Remove objects smaller than min_size from label image.

    Parameters
    ----------
    label_img : np.ndarray
        2D label image
    min_size : int
        Minimum object size

    Returns
    -------
    cleaned : np.ndarray
        Label image with small objects removed (relabeled to background)
    """
    unique, counts = np.unique(label_img, return_counts=True)

    # Background label (0) and labels with size >= min_size
    valid_labels = unique[counts >= min_size]

    # Create output
    cleaned = np.zeros_like(label_img)
    for label_id in valid_labels:
        if label_id > 0:  # Skip background
            cleaned[label_img == label_id] = label_id

    # Relabel contiguously using scipy
    cleaned, _ = ndimage.label(cleaned)

    return cleaned


def relabel_contiguous(label_img: np.ndarray) -> np.ndarray:
    """Relabel a label image to use contiguous IDs starting from 1.

    Parameters
    ----------
    label_img : np.ndarray
        Label image (may have gaps in label IDs)

    Returns
    -------
    relabeled : np.ndarray
        Relabeled image with contiguous IDs
    """
    unique_labels = np.unique(label_img)
    relabeled = np.zeros_like(label_img)

    new_id = 1
    for old_id in unique_labels:
        if old_id == 0:  # Skip background
            continue
        relabeled[label_img == old_id] = new_id
        new_id += 1

    return relabeled.astype(label_img.dtype)


def apply_morphological_separation(
    label_frame: np.ndarray,
    opening_radius: int = 1,
    closing_radius: int = 1,
) -> np.ndarray:
    """Apply morphological opening and closing to separate/fill objects.

    Parameters
    ----------
    label_frame : np.ndarray
        2D label image
    opening_radius : int
        Radius for morphological opening (erosion + dilation)
    closing_radius : int
        Radius for morphological closing (dilation + erosion)

    Returns
    -------
    refined : np.ndarray
        Refined label image after morphological operations
    """
    if label_frame.max() == 0:
        return label_frame.astype(np.uint16)

    binary = label_frame > 0

    # Opening: erosion then dilation (removes small objects/separates touching)
    if opening_radius > 0:
        footprint = np.ones((2*opening_radius+1, 2*opening_radius+1))
        binary = binary_erosion(binary, footprint=footprint)
        binary = binary_dilation(binary, footprint=footprint)

    # Closing: dilation then erosion (fills small holes)
    if closing_radius > 0:
        footprint = np.ones((2*closing_radius+1, 2*closing_radius+1))
        binary = binary_dilation(binary, footprint=footprint)
        binary = binary_erosion(binary, footprint=footprint)

    # Relabel connected components using scipy
    refined, _ = ndimage.label(binary)

    return refined.astype(np.uint16)
