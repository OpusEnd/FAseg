
"""General configuration defaults for segmentation and tracking."""

from dataclasses import dataclass, field

@dataclass
class SegmentationConfig:
    prob_thresh: float = 0.5
    nms_thresh: float = 0.4
    use_stardist: bool = False  # set True when your StarDist model is ready
    use_multiscale: bool = True  # use multi-scale Gaussian features
    sigmas: tuple[float, ...] = (2.0, 4.0)

@dataclass
class LinkingConfig:
    iou_thresh: float = 0.1
    max_displacement: float = 20.0  # max centroid distance (pixels) between adjacent frames

@dataclass
class Config:
    seg: SegmentationConfig = field(default_factory=SegmentationConfig)
    linking: LinkingConfig = field(default_factory=LinkingConfig)
