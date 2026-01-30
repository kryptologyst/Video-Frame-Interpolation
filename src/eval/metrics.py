"""Evaluation metrics for video frame interpolation."""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple

try:
    import lpips
    LPIPS_AVAILABLE = True
except ImportError:
    LPIPS_AVAILABLE = False


class FrameInterpolationMetrics:
    """Evaluation metrics for frame interpolation."""
    
    def __init__(self, device: torch.device):
        """Initialize metrics.
        
        Args:
            device: Device to run computations on.
        """
        self.device = device
        
        # Initialize LPIPS if available
        if LPIPS_AVAILABLE:
            self.lpips_model = lpips.LPIPS(net='alex').to(device)
        else:
            self.lpips_model = None
    
    def compute_psnr(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        max_val: float = 1.0
    ) -> torch.Tensor:
        """Compute Peak Signal-to-Noise Ratio (PSNR).
        
        Args:
            pred: Predicted frame.
            target: Target frame.
            max_val: Maximum pixel value.
            
        Returns:
            PSNR value.
        """
        mse = F.mse_loss(pred, target)
        psnr = 20 * torch.log10(max_val / torch.sqrt(mse))
        return psnr
    
    def compute_ssim(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        data_range: float = 1.0,
        size_average: bool = True
    ) -> torch.Tensor:
        """Compute Structural Similarity Index (SSIM).
        
        Args:
            pred: Predicted frame.
            target: Target frame.
            data_range: Data range of the images.
            size_average: Whether to average over spatial dimensions.
            
        Returns:
            SSIM value.
        """
        return self._ssim(pred, target, data_range, size_average)
    
    def compute_lpips(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """Compute Learned Perceptual Image Patch Similarity (LPIPS).
        
        Args:
            pred: Predicted frame.
            target: Target frame.
            
        Returns:
            LPIPS value.
        """
        if self.lpips_model is None:
            return torch.tensor(0.0, device=self.device)
        
        return self.lpips_model(pred, target).mean()
    
    def compute_temporal_consistency(
        self,
        pred_frame: torch.Tensor,
        frame1: torch.Tensor,
        frame2: torch.Tensor,
        alpha: float = 0.5
    ) -> torch.Tensor:
        """Compute temporal consistency metric.
        
        Args:
            pred_frame: Predicted interpolated frame.
            frame1: First input frame.
            frame2: Second input frame.
            alpha: Interpolation weight.
            
        Returns:
            Temporal consistency score.
        """
        # Compute optical flow between frames
        flow_forward = self._compute_optical_flow(frame1, pred_frame)
        flow_backward = self._compute_optical_flow(pred_frame, frame2)
        
        # Expected flow based on interpolation weight
        expected_flow_forward = self._compute_optical_flow(frame1, frame2) * alpha
        expected_flow_backward = self._compute_optical_flow(frame2, frame1) * (1 - alpha)
        
        # Compute flow consistency
        flow_consistency_forward = F.mse_loss(flow_forward, expected_flow_forward)
        flow_consistency_backward = F.mse_loss(flow_backward, expected_flow_backward)
        
        temporal_consistency = flow_consistency_forward + flow_consistency_backward
        
        return temporal_consistency
    
    def compute_all_metrics(
        self,
        pred_frame: torch.Tensor,
        target_frame: torch.Tensor,
        frame1: torch.Tensor,
        frame2: torch.Tensor,
        alpha: float = 0.5
    ) -> Dict[str, torch.Tensor]:
        """Compute all evaluation metrics.
        
        Args:
            pred_frame: Predicted interpolated frame.
            target_frame: Ground truth target frame.
            frame1: First input frame.
            frame2: Second input frame.
            alpha: Interpolation weight.
            
        Returns:
            Dictionary containing all metrics.
        """
        metrics = {}
        
        # PSNR
        metrics['psnr'] = self.compute_psnr(pred_frame, target_frame)
        
        # SSIM
        metrics['ssim'] = self.compute_ssim(pred_frame, target_frame)
        
        # LPIPS
        metrics['lpips'] = self.compute_lpips(pred_frame, target_frame)
        
        # Temporal consistency
        metrics['temporal_consistency'] = self.compute_temporal_consistency(
            pred_frame, frame1, frame2, alpha
        )
        
        return metrics
    
    def _ssim(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        data_range: float,
        size_average: bool
    ) -> torch.Tensor:
        """Compute SSIM between two images.
        
        Args:
            x: First image.
            y: Second image.
            data_range: Data range.
            size_average: Whether to average.
            
        Returns:
            SSIM value.
        """
        # Constants
        C1 = (0.01 * data_range) ** 2
        C2 = (0.03 * data_range) ** 2
        
        # Compute means
        mu_x = F.avg_pool2d(x, 3, 1, 1)
        mu_y = F.avg_pool2d(y, 3, 1, 1)
        
        # Compute variances and covariance
        mu_x_sq = mu_x ** 2
        mu_y_sq = mu_y ** 2
        mu_xy = mu_x * mu_y
        
        sigma_x_sq = F.avg_pool2d(x * x, 3, 1, 1) - mu_x_sq
        sigma_y_sq = F.avg_pool2d(y * y, 3, 1, 1) - mu_y_sq
        sigma_xy = F.avg_pool2d(x * y, 3, 1, 1) - mu_xy
        
        # Compute SSIM
        ssim = ((2 * mu_xy + C1) * (2 * sigma_xy + C2)) / \
               ((mu_x_sq + mu_y_sq + C1) * (sigma_x_sq + sigma_y_sq + C2))
        
        if size_average:
            return ssim.mean()
        else:
            return ssim
    
    def _compute_optical_flow(
        self,
        frame1: torch.Tensor,
        frame2: torch.Tensor
    ) -> torch.Tensor:
        """Compute optical flow between two frames (simplified).
        
        Args:
            frame1: First frame.
            frame2: Second frame.
            
        Returns:
            Optical flow field.
        """
        # Convert to grayscale
        gray1 = 0.299 * frame1[:, 0:1] + 0.587 * frame1[:, 1:2] + 0.114 * frame1[:, 2:3]
        gray2 = 0.299 * frame2[:, 0:1] + 0.587 * frame2[:, 1:2] + 0.114 * frame2[:, 2:3]
        
        # Compute gradients
        grad_x1 = gray1[:, :, :, 1:] - gray1[:, :, :, :-1]
        grad_y1 = gray1[:, :, 1:, :] - gray1[:, :, :-1, :]
        grad_t1 = gray2[:, :, :, :-1] - gray1[:, :, :, :-1]
        
        # Simple optical flow estimation (Lucas-Kanade inspired)
        flow_x = torch.zeros_like(gray1[:, :, :-1, :-1])
        flow_y = torch.zeros_like(gray1[:, :, :-1, :-1])
        
        # Avoid division by zero
        denominator = grad_x1 ** 2 + grad_y1 ** 2 + 1e-8
        
        flow_x = -grad_x1 * grad_t1 / denominator
        flow_y = -grad_y1 * grad_t1 / denominator
        
        # Pad to original size
        flow_x = F.pad(flow_x, (0, 1, 0, 1))
        flow_y = F.pad(flow_y, (0, 1, 0, 1))
        
        flow = torch.stack([flow_x, flow_y], dim=1)
        
        return flow


class MetricsAggregator:
    """Aggregator for computing average metrics across batches."""
    
    def __init__(self):
        """Initialize metrics aggregator."""
        self.reset()
    
    def reset(self) -> None:
        """Reset all accumulated metrics."""
        self.metrics_sum = {}
        self.count = 0
    
    def update(self, metrics: Dict[str, torch.Tensor]) -> None:
        """Update aggregated metrics.
        
        Args:
            metrics: Dictionary of metrics to aggregate.
        """
        for key, value in metrics.items():
            if key not in self.metrics_sum:
                self.metrics_sum[key] = 0.0
            self.metrics_sum[key] += value.item()
        
        self.count += 1
    
    def compute_averages(self) -> Dict[str, float]:
        """Compute average metrics.
        
        Returns:
            Dictionary of average metrics.
        """
        if self.count == 0:
            return {}
        
        averages = {}
        for key, total in self.metrics_sum.items():
            averages[key] = total / self.count
        
        return averages
