"""Video processing utilities."""

import cv2
import numpy as np
import torch
from typing import List, Tuple, Union, Optional


def read_video_frames(video_path: str, max_frames: Optional[int] = None) -> List[np.ndarray]:
    """Read frames from a video file.
    
    Args:
        video_path: Path to video file.
        max_frames: Maximum number of frames to read.
        
    Returns:
        List of frames as numpy arrays.
    """
    cap = cv2.VideoCapture(video_path)
    frames = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frames.append(frame)
        
        if max_frames is not None and len(frames) >= max_frames:
            break
    
    cap.release()
    return frames


def write_video_frames(frames: List[np.ndarray], output_path: str, fps: int = 30) -> None:
    """Write frames to a video file.
    
    Args:
        frames: List of frames as numpy arrays.
        output_path: Output video path.
        fps: Frames per second.
    """
    if not frames:
        return
    
    height, width = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    for frame in frames:
        out.write(frame)
    
    out.release()


def resize_frames(frames: List[np.ndarray], size: Tuple[int, int]) -> List[np.ndarray]:
    """Resize frames to specified dimensions.
    
    Args:
        frames: List of frames.
        size: Target size (height, width).
        
    Returns:
        List of resized frames.
    """
    return [cv2.resize(frame, (size[1], size[0])) for frame in frames]


def frames_to_tensor(frames: List[np.ndarray]) -> torch.Tensor:
    """Convert frames to PyTorch tensor.
    
    Args:
        frames: List of frames as numpy arrays.
        
    Returns:
        PyTorch tensor of shape (T, H, W, C).
    """
    frames_array = np.stack(frames, axis=0)
    # Convert from HWC to CHW format
    frames_tensor = torch.from_numpy(frames_array).permute(0, 3, 1, 2)
    return frames_tensor.float() / 255.0


def tensor_to_frames(tensor: torch.Tensor) -> List[np.ndarray]:
    """Convert PyTorch tensor to frames.
    
    Args:
        tensor: PyTorch tensor of shape (T, C, H, W) or (C, H, W).
        
    Returns:
        List of frames as numpy arrays.
    """
    if tensor.dim() == 3:
        tensor = tensor.unsqueeze(0)
    
    # Convert from CHW to HWC format
    frames_array = tensor.permute(0, 2, 3, 1).cpu().numpy()
    frames_array = np.clip(frames_array * 255.0, 0, 255).astype(np.uint8)
    
    return [frames_array[i] for i in range(frames_array.shape[0])]


def compute_optical_flow(frame1: np.ndarray, frame2: np.ndarray, method: str = "farneback") -> np.ndarray:
    """Compute optical flow between two frames.
    
    Args:
        frame1: First frame.
        frame2: Second frame.
        method: Optical flow method ("farneback", "lucas_kanade").
        
    Returns:
        Optical flow field.
    """
    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
    
    if method == "farneback":
        flow = cv2.calcOpticalFlowFarneback(
            gray1, gray2, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
    elif method == "lucas_kanade":
        # Lucas-Kanade method requires feature detection
        corners = cv2.goodFeaturesToTrack(gray1, maxCorners=100, qualityLevel=0.3, minDistance=7)
        if corners is not None:
            next_corners, status, _ = cv2.calcOpticalFlowPyrLK(gray1, gray2, corners, None)
            # Convert sparse flow to dense flow (simplified)
            flow = np.zeros((gray1.shape[0], gray1.shape[1], 2), dtype=np.float32)
            for i, (corner, next_corner, st) in enumerate(zip(corners, next_corners, status)):
                if st[0]:
                    x1, y1 = corner[0].astype(int)
                    x2, y2 = next_corner[0].astype(int)
                    if 0 <= x1 < flow.shape[1] and 0 <= y1 < flow.shape[0]:
                        flow[y1, x1] = [x2 - x1, y2 - y1]
        else:
            flow = np.zeros((gray1.shape[0], gray1.shape[1], 2), dtype=np.float32)
    else:
        raise ValueError(f"Unknown optical flow method: {method}")
    
    return flow


def warp_frame(frame: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """Warp frame using optical flow.
    
    Args:
        frame: Input frame.
        flow: Optical flow field.
        
    Returns:
        Warped frame.
    """
    h, w = frame.shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    
    # Apply flow
    x_new = x + flow[:, :, 0]
    y_new = y + flow[:, :, 1]
    
    # Create warped frame
    warped = cv2.remap(frame, x_new, y_new, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    
    return warped


def interpolate_frames_linear(frame1: np.ndarray, frame2: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Linear interpolation between two frames.
    
    Args:
        frame1: First frame.
        frame2: Second frame.
        alpha: Interpolation weight (0.0 = frame1, 1.0 = frame2).
        
    Returns:
        Interpolated frame.
    """
    return cv2.addWeighted(frame1, 1 - alpha, frame2, alpha, 0)


def interpolate_frames_flow(frame1: np.ndarray, frame2: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Flow-based interpolation between two frames.
    
    Args:
        frame1: First frame.
        frame2: Second frame.
        alpha: Interpolation weight.
        
    Returns:
        Interpolated frame.
    """
    # Compute forward and backward flow
    flow_forward = compute_optical_flow(frame1, frame2)
    flow_backward = compute_optical_flow(frame2, frame1)
    
    # Warp frames
    frame1_warped = warp_frame(frame1, flow_forward * alpha)
    frame2_warped = warp_frame(frame2, flow_backward * (1 - alpha))
    
    # Blend warped frames
    interpolated = cv2.addWeighted(frame1_warped, 1 - alpha, frame2_warped, alpha, 0)
    
    return interpolated
