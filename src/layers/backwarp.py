"""Backward warping layer for optical flow."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class BackWarp(nn.Module):
    """Backward warping layer using optical flow.
    
    This layer warps an input frame using optical flow field by performing
    backward mapping from the target frame to the source frame.
    """
    
    def __init__(self):
        """Initialize backward warping layer."""
        super().__init__()
    
    def forward(
        self,
        frame: torch.Tensor,
        flow: torch.Tensor
    ) -> torch.Tensor:
        """Forward pass for backward warping.
        
        Args:
            frame: Input frame to warp (B, C, H, W).
            flow: Optical flow field (B, 2, H, W).
            
        Returns:
            Warped frame (B, C, H, W).
        """
        batch_size, channels, height, width = frame.shape
        
        # Create coordinate grid
        grid_y, grid_x = torch.meshgrid(
            torch.arange(height, device=frame.device),
            torch.arange(width, device=frame.device),
            indexing='ij'
        )
        grid = torch.stack([grid_x, grid_y], dim=0).float()
        grid = grid.unsqueeze(0).expand(batch_size, -1, -1, -1)
        
        # Apply flow (backward mapping)
        grid = grid + flow
        
        # Normalize grid to [-1, 1] for grid_sample
        grid[:, 0] = 2.0 * grid[:, 0] / (width - 1) - 1.0
        grid[:, 1] = 2.0 * grid[:, 1] / (height - 1) - 1.0
        
        # Permute grid for grid_sample (B, H, W, 2)
        grid = grid.permute(0, 2, 3, 1)
        
        # Perform backward warping
        warped_frame = F.grid_sample(
            frame,
            grid,
            mode='bilinear',
            padding_mode='border',
            align_corners=True
        )
        
        return warped_frame
    
    def forward_with_mask(
        self,
        frame: torch.Tensor,
        flow: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass with occlusion mask.
        
        Args:
            frame: Input frame to warp (B, C, H, W).
            flow: Optical flow field (B, 2, H, W).
            
        Returns:
            Tuple of (warped_frame, occlusion_mask).
        """
        batch_size, channels, height, width = frame.shape
        
        # Create coordinate grid
        grid_y, grid_x = torch.meshgrid(
            torch.arange(height, device=frame.device),
            torch.arange(width, device=frame.device),
            indexing='ij'
        )
        grid = torch.stack([grid_x, grid_y], dim=0).float()
        grid = grid.unsqueeze(0).expand(batch_size, -1, -1, -1)
        
        # Apply flow
        grid = grid + flow
        
        # Create occlusion mask based on flow magnitude
        flow_magnitude = torch.norm(flow, dim=1, keepdim=True)
        occlusion_mask = torch.exp(-flow_magnitude / 10.0)  # Simple occlusion estimation
        
        # Normalize grid to [-1, 1]
        grid[:, 0] = 2.0 * grid[:, 0] / (width - 1) - 1.0
        grid[:, 1] = 2.0 * grid[:, 1] / (height - 1) - 1.0
        
        # Permute grid for grid_sample
        grid = grid.permute(0, 2, 3, 1)
        
        # Perform backward warping
        warped_frame = F.grid_sample(
            frame,
            grid,
            mode='bilinear',
            padding_mode='border',
            align_corners=True
        )
        
        return warped_frame, occlusion_mask
