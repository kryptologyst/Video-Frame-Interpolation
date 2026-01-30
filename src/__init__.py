"""Package initialization for video frame interpolation."""

__version__ = "1.0.0"
__author__ = "Video Frame Interpolation Team"
__email__ = "team@example.com"

from .models.superslomo import SuperSloMo
from .data.video_dataset import VideoFrameInterpolationDataset, create_data_loaders
from .train.trainer import Trainer
from .eval.evaluator import Evaluator
from .eval.metrics import FrameInterpolationMetrics
from .utils.device import get_device, set_seed
from .utils.video import read_video_frames, interpolate_frames_flow

__all__ = [
    "SuperSloMo",
    "VideoFrameInterpolationDataset",
    "create_data_loaders",
    "Trainer",
    "Evaluator",
    "FrameInterpolationMetrics",
    "get_device",
    "set_seed",
    "read_video_frames",
    "interpolate_frames_flow",
]
