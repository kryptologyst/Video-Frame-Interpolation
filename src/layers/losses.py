"""Loss functions for video frame interpolation."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional

try:
    import lpips
    LPIPS_AVAILABLE = True
except ImportError:
    LPIPS_AVAILABLE = False


class FrameInterpolationLoss(nn.Module):
    """Combined loss function for frame interpolation.
    
    This loss combines reconstruction loss, perceptual loss, temporal consistency loss,
    and optical flow loss for training video frame interpolation models.
    """
    
    def __init__(
        self,
        reconstruction_weight: float = 1.0,
        perceptual_weight: float = 0.1,
        temporal_consistency_weight: float = 0.1,
        optical_flow_weight: float = 0.05,
        use_lpips: bool = True
    ):
        """Initialize loss function.
        
        Args:
            reconstruction_weight: Weight for reconstruction loss.
            perceptual_weight: Weight for perceptual loss.
            temporal_consistency_weight: Weight for temporal consistency loss.
            optical_flow_weight: Weight for optical flow loss.
            use_lpips: Whether to use LPIPS for perceptual loss.
        """
        super().__init__()
        
        self.reconstruction_weight = reconstruction_weight
        self.perceptual_weight = perceptual_weight
        self.temporal_consistency_weight = temporal_consistency_weight
        self.optical_flow_weight = optical_flow_weight
        
        # Reconstruction loss (L1 + L2)
        self.l1_loss = nn.L1Loss()
        self.l2_loss = nn.MSELoss()
        
        # Perceptual loss
        if use_lpips and LPIPS_AVAILABLE:
            self.perceptual_loss = lpips.LPIPS(net='alex')
        else:
            self.perceptual_loss = None
        
        # Temporal consistency loss
        self.temporal_loss = TemporalConsistencyLoss()
        
        # Optical flow loss
        self.flow_loss = OpticalFlowLoss()
        
    def forward(
        self,
        pred_frame: torch.Tensor,
        target_frame: torch.Tensor,
        frame1: torch.Tensor,
        frame2: torch.Tensor,
        flow_forward: Optional[torch.Tensor] = None,
        flow_backward: Optional[torch.Tensor] = None,
        occlusion_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """Compute combined loss.
        
        Args:
            pred_frame: Predicted interpolated frame.
            target_frame: Ground truth target frame.
            frame1: First input frame.
            frame2: Second input frame.
            flow_forward: Forward optical flow.
            flow_backward: Backward optical flow.
            occlusion_mask: Occlusion mask.
            
        Returns:
            Dictionary containing individual losses and total loss.
        """
        losses = {}
        
        # Reconstruction loss
        l1_loss = self.l1_loss(pred_frame, target_frame)
        l2_loss = self.l2_loss(pred_frame, target_frame)
        reconstruction_loss = l1_loss + l2_loss
        
        losses['l1_loss'] = l1_loss
        losses['l2_loss'] = l2_loss
        losses['reconstruction_loss'] = reconstruction_loss
        
        # Perceptual loss
        if self.perceptual_loss is not None:
            perceptual_loss = self.perceptual_loss(pred_frame, target_frame).mean()
            losses['perceptual_loss'] = perceptual_loss
        else:
            perceptual_loss = torch.tensor(0.0, device=pred_frame.device)
            losses['perceptual_loss'] = perceptual_loss
        
        # Temporal consistency loss
        temporal_loss = self.temporal_loss(
            pred_frame, frame1, frame2, occlusion_mask
        )
        losses['temporal_loss'] = temporal_loss
        
        # Optical flow loss
        flow_loss = torch.tensor(0.0, device=pred_frame.device)
        if flow_forward is not None and flow_backward is not None:
            flow_loss = self.flow_loss(flow_forward, flow_backward)
        losses['flow_loss'] = flow_loss
        
        # Total loss
        total_loss = (
            self.reconstruction_weight * reconstruction_loss +
            self.perceptual_weight * perceptual_loss +
            self.temporal_consistency_weight * temporal_loss +
            self.optical_flow_weight * flow_loss
        )
        
        losses['total_loss'] = total_loss
        
        return losses


class TemporalConsistencyLoss(nn.Module):
    """Temporal consistency loss for video frame interpolation."""
    
    def __init__(self):
        """Initialize temporal consistency loss."""
        super().__init__()
        
    def forward(
        self,
        pred_frame: torch.Tensor,
        frame1: torch.Tensor,
        frame2: torch.Tensor,
        occlusion_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Compute temporal consistency loss.
        
        Args:
            pred_frame: Predicted interpolated frame.
            frame1: First input frame.
            frame2: Second input frame.
            occlusion_mask: Occlusion mask.
            
        Returns:
            Temporal consistency loss.
        """
        # Compute gradients
        pred_grad_x = torch.abs(pred_frame[:, :, :, 1:] - pred_frame[:, :, :, :-1])
        pred_grad_y = torch.abs(pred_frame[:, :, 1:, :] - pred_frame[:, :, :-1, :])
        
        frame1_grad_x = torch.abs(frame1[:, :, :, 1:] - frame1[:, :, :, :-1])
        frame1_grad_y = torch.abs(frame1[:, :, 1:, :] - frame1[:, :, :-1, :])
        
        frame2_grad_x = torch.abs(frame2[:, :, :, 1:] - frame2[:, :, :, :-1])
        frame2_grad_y = torch.abs(frame2[:, :, 1:, :] - frame2[:, :, :-1, :])
        
        # Temporal consistency loss
        temporal_loss_x = torch.mean(torch.abs(pred_grad_x - 0.5 * (frame1_grad_x + frame2_grad_x)))
        temporal_loss_y = torch.mean(torch.abs(pred_grad_y - 0.5 * (frame1_grad_y + frame2_grad_y)))
        
        temporal_loss = temporal_loss_x + temporal_loss_y
        
        return temporal_loss


class OpticalFlowLoss(nn.Module):
    """Optical flow consistency loss."""
    
    def __init__(self):
        """Initialize optical flow loss."""
        super().__init__()
        
    def forward(
        self,
        flow_forward: torch.Tensor,
        flow_backward: torch.Tensor
    ) -> torch.Tensor:
        """Compute optical flow consistency loss.
        
        Args:
            flow_forward: Forward optical flow.
            flow_backward: Backward optical flow.
            
        Returns:
            Optical flow consistency loss.
        """
        # Flow magnitude consistency
        flow_magnitude_forward = torch.norm(flow_forward, dim=1)
        flow_magnitude_backward = torch.norm(flow_backward, dim=1)
        
        magnitude_loss = torch.mean(torch.abs(flow_magnitude_forward - flow_magnitude_backward))
        
        # Flow smoothness
        flow_smoothness_forward = self._compute_smoothness_loss(flow_forward)
        flow_smoothness_backward = self._compute_smoothness_loss(flow_backward)
        
        smoothness_loss = flow_smoothness_forward + flow_smoothness_backward
        
        return magnitude_loss + 0.1 * smoothness_loss
    
    def _compute_smoothness_loss(self, flow: torch.Tensor) -> torch.Tensor:
        """Compute flow smoothness loss.
        
        Args:
            flow: Optical flow field.
            
        Returns:
            Smoothness loss.
        """
        flow_x = flow[:, 0, :, :]
        flow_y = flow[:, 1, :, :]
        
        # Compute gradients
        grad_x_x = torch.abs(flow_x[:, :, 1:] - flow_x[:, :, :-1])
        grad_x_y = torch.abs(flow_x[:, 1:, :] - flow_x[:, :-1, :])
        grad_y_x = torch.abs(flow_y[:, :, 1:] - flow_y[:, :, :-1])
        grad_y_y = torch.abs(flow_y[:, 1:, :] - flow_y[:, :-1, :])
        
        smoothness_loss = torch.mean(grad_x_x) + torch.mean(grad_x_y) + torch.mean(grad_y_x) + torch.mean(grad_y_y)
        
        return smoothness_loss


class CharbonnierLoss(nn.Module):
    """Charbonnier loss for robust training."""
    
    def __init__(self, epsilon: float = 1e-3):
        """Initialize Charbonnier loss.
        
        Args:
            epsilon: Small constant for numerical stability.
        """
        super().__init__()
        self.epsilon = epsilon
        
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute Charbonnier loss.
        
        Args:
            pred: Predicted values.
            target: Target values.
            
        Returns:
            Charbonnier loss.
        """
        diff = pred - target
        loss = torch.sqrt(diff * diff + self.epsilon)
        return torch.mean(loss)
