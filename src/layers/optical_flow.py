"""Optical flow estimation layers."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class PWCFlowEstimator(nn.Module):
    """PWC-Net based optical flow estimator.
    
    A simplified implementation of PWC-Net for optical flow estimation
    between two consecutive frames.
    """
    
    def __init__(self, max_displacement: int = 4):
        """Initialize PWC flow estimator.
        
        Args:
            max_displacement: Maximum displacement for correlation.
        """
        super().__init__()
        
        self.max_displacement = max_displacement
        
        # Feature extraction networks
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(3, 16, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, 2, 1),  # 1/2
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, 2, 1),  # 1/4
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 96, 3, 2, 1),  # 1/8
            nn.ReLU(inplace=True),
            nn.Conv2d(96, 96, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, 128, 3, 2, 1),  # 1/16
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 196, 3, 2, 1),  # 1/32
            nn.ReLU(inplace=True),
            nn.Conv2d(196, 196, 3, 1, 1),
            nn.ReLU(inplace=True)
        )
        
        # Flow estimation networks at different scales
        self.flow_estimators = nn.ModuleList([
            self._build_flow_estimator(196, 2),  # 1/32
            self._build_flow_estimator(128 + 2, 2),  # 1/16
            self._build_flow_estimator(96 + 2, 2),   # 1/8
            self._build_flow_estimator(64 + 2, 2),  # 1/4
            self._build_flow_estimator(32 + 2, 2)   # 1/2
        ])
        
        # Upsampling layers
        self.upsamplers = nn.ModuleList([
            nn.ConvTranspose2d(2, 2, 4, 2, 1),  # 1/32 -> 1/16
            nn.ConvTranspose2d(2, 2, 4, 2, 1),  # 1/16 -> 1/8
            nn.ConvTranspose2d(2, 2, 4, 2, 1),  # 1/8 -> 1/4
            nn.ConvTranspose2d(2, 2, 4, 2, 1),  # 1/4 -> 1/2
            nn.ConvTranspose2d(2, 2, 4, 2, 1)   # 1/2 -> 1/1
        ])
        
    def _build_flow_estimator(self, in_channels: int, out_channels: int) -> nn.Module:
        """Build flow estimator for a specific scale.
        
        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            
        Returns:
            Flow estimator network.
        """
        return nn.Sequential(
            nn.Conv2d(in_channels, 128, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 96, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, 64, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, out_channels, 3, 1, 1)
        )
    
    def _correlation_layer(
        self,
        feature1: torch.Tensor,
        feature2: torch.Tensor
    ) -> torch.Tensor:
        """Compute correlation between features.
        
        Args:
            feature1: Features from first frame.
            feature2: Features from second frame.
            
        Returns:
            Correlation volume.
        """
        batch_size, channels, height, width = feature1.shape
        
        # Pad feature2 for correlation
        pad_size = self.max_displacement
        feature2_padded = F.pad(feature2, (pad_size, pad_size, pad_size, pad_size))
        
        # Compute correlation
        correlation_volume = []
        
        for dy in range(-pad_size, pad_size + 1):
            for dx in range(-pad_size, pad_size + 1):
                shifted_feature2 = feature2_padded[
                    :, :, pad_size + dy:pad_size + dy + height,
                    pad_size + dx:pad_size + dx + width
                ]
                correlation = torch.sum(feature1 * shifted_feature2, dim=1, keepdim=True)
                correlation_volume.append(correlation)
        
        correlation_volume = torch.cat(correlation_volume, dim=1)
        
        return correlation_volume
    
    def forward(
        self,
        frame1: torch.Tensor,
        frame2: torch.Tensor
    ) -> torch.Tensor:
        """Forward pass.
        
        Args:
            frame1: First input frame (B, C, H, W).
            frame2: Second input frame (B, C, H, W).
            
        Returns:
            Optical flow field (B, 2, H, W).
        """
        # Extract features at multiple scales
        features1 = self._extract_multiscale_features(frame1)
        features2 = self._extract_multiscale_features(frame2)
        
        # Estimate flow at coarsest scale
        correlation = self._correlation_layer(features1[-1], features2[-1])
        flow = self.flow_estimators[0](correlation)
        
        # Refine flow at finer scales
        for i in range(1, len(self.flow_estimators)):
            # Upsample previous flow
            flow_upsampled = self.upsamplers[i-1](flow)
            
            # Warp features2 using upsampled flow
            warped_features2 = self._warp_features(features2[-(i+1)], flow_upsampled)
            
            # Compute correlation
            correlation = self._correlation_layer(features1[-(i+1)], warped_features2)
            
            # Concatenate with upsampled flow
            flow_input = torch.cat([correlation, flow_upsampled], dim=1)
            
            # Estimate residual flow
            residual_flow = self.flow_estimators[i](flow_input)
            
            # Update flow
            flow = flow_upsampled + residual_flow
        
        # Final upsampling to original resolution
        flow = self.upsamplers[-1](flow)
        
        return flow
    
    def _extract_multiscale_features(self, frame: torch.Tensor) -> list:
        """Extract features at multiple scales.
        
        Args:
            frame: Input frame.
            
        Returns:
            List of features at different scales.
        """
        features = []
        x = frame
        
        # Extract features at different scales
        for i, layer in enumerate(self.feature_extractor):
            x = layer(x)
            if i in [5, 9, 13, 17]:  # After downsampling layers
                features.append(x)
        
        return features
    
    def _warp_features(
        self,
        features: torch.Tensor,
        flow: torch.Tensor
    ) -> torch.Tensor:
        """Warp features using optical flow.
        
        Args:
            features: Input features.
            flow: Optical flow field.
            
        Returns:
            Warped features.
        """
        batch_size, channels, height, width = features.shape
        
        # Create coordinate grid
        grid_y, grid_x = torch.meshgrid(
            torch.arange(height, device=features.device),
            torch.arange(width, device=features.device),
            indexing='ij'
        )
        grid = torch.stack([grid_x, grid_y], dim=0).float()
        grid = grid.unsqueeze(0).expand(batch_size, -1, -1, -1)
        
        # Apply flow
        grid = grid + flow
        
        # Normalize grid to [-1, 1]
        grid[:, 0] = 2.0 * grid[:, 0] / (width - 1) - 1.0
        grid[:, 1] = 2.0 * grid[:, 1] / (height - 1) - 1.0
        
        # Permute grid for grid_sample
        grid = grid.permute(0, 2, 3, 1)
        
        # Warp features
        warped_features = F.grid_sample(
            features, grid, mode='bilinear', padding_mode='border', align_corners=True
        )
        
        return warped_features
