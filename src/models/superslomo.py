"""SuperSloMo model for video frame interpolation."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple

from ..layers.optical_flow import PWCFlowEstimator
from ..layers.backwarp import BackWarp


class SuperSloMo(nn.Module):
    """SuperSloMo model for video frame interpolation.
    
    This model implements the SuperSloMo architecture for generating intermediate
    frames between two consecutive video frames using optical flow estimation
    and adaptive warping.
    """
    
    def __init__(
        self,
        input_channels: int = 6,
        hidden_channels: int = 64,
        num_layers: int = 4,
        use_optical_flow: bool = True,
        flow_estimation: str = "pwc"
    ):
        """Initialize SuperSloMo model.
        
        Args:
            input_channels: Number of input channels (3 for each frame).
            hidden_channels: Number of hidden channels.
            num_layers: Number of layers in the network.
            use_optical_flow: Whether to use optical flow estimation.
            flow_estimation: Type of flow estimation ("pwc", "flownet2", "farneback").
        """
        super().__init__()
        
        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.use_optical_flow = use_optical_flow
        self.flow_estimation = flow_estimation
        
        # Optical flow estimator
        if self.use_optical_flow:
            if flow_estimation == "pwc":
                self.flow_estimator = PWCFlowEstimator()
            else:
                raise ValueError(f"Unsupported flow estimation method: {flow_estimation}")
        
        # Backward warping layer
        self.backwarp = BackWarp()
        
        # Feature extraction network
        self.feature_extractor = self._build_feature_extractor()
        
        # Flow refinement network
        self.flow_refiner = self._build_flow_refiner()
        
        # Frame synthesis network
        self.frame_synthesizer = self._build_frame_synthesizer()
        
        # Softmax splatting for occlusion handling
        self.occlusion_estimator = self._build_occlusion_estimator()
        
    def _build_feature_extractor(self) -> nn.Module:
        """Build feature extraction network.
        
        Returns:
            Feature extraction network.
        """
        layers = []
        
        # Initial convolution
        layers.extend([
            nn.Conv2d(self.input_channels, self.hidden_channels, 3, 1, 1),
            nn.ReLU(inplace=True)
        ])
        
        # Hidden layers
        for _ in range(self.num_layers - 2):
            layers.extend([
                nn.Conv2d(self.hidden_channels, self.hidden_channels, 3, 1, 1),
                nn.ReLU(inplace=True)
            ])
        
        # Final convolution
        layers.append(nn.Conv2d(self.hidden_channels, self.hidden_channels, 3, 1, 1))
        
        return nn.Sequential(*layers)
    
    def _build_flow_refiner(self) -> nn.Module:
        """Build flow refinement network.
        
        Returns:
            Flow refinement network.
        """
        return nn.Sequential(
            nn.Conv2d(self.hidden_channels + 4, self.hidden_channels, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.hidden_channels, self.hidden_channels, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.hidden_channels, 2, 3, 1, 1)
        )
    
    def _build_frame_synthesizer(self) -> nn.Module:
        """Build frame synthesis network.
        
        Returns:
            Frame synthesis network.
        """
        return nn.Sequential(
            nn.Conv2d(self.hidden_channels + 6, self.hidden_channels, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.hidden_channels, self.hidden_channels, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.hidden_channels, 3, 3, 1, 1),
            nn.Sigmoid()
        )
    
    def _build_occlusion_estimator(self) -> nn.Module:
        """Build occlusion estimation network.
        
        Returns:
            Occlusion estimation network.
        """
        return nn.Sequential(
            nn.Conv2d(self.hidden_channels + 4, self.hidden_channels, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.hidden_channels, self.hidden_channels, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.hidden_channels, 1, 3, 1, 1),
            nn.Sigmoid()
        )
    
    def forward(
        self,
        frame1: torch.Tensor,
        frame2: torch.Tensor,
        alpha: float = 0.5
    ) -> Dict[str, torch.Tensor]:
        """Forward pass.
        
        Args:
            frame1: First input frame (B, C, H, W).
            frame2: Second input frame (B, C, H, W).
            alpha: Interpolation weight (0.0 = frame1, 1.0 = frame2).
            
        Returns:
            Dictionary containing interpolated frame and intermediate results.
        """
        batch_size, channels, height, width = frame1.shape
        
        # Concatenate input frames
        input_frames = torch.cat([frame1, frame2], dim=1)
        
        # Extract features
        features = self.feature_extractor(input_frames)
        
        # Estimate optical flow
        if self.use_optical_flow:
            flow_forward = self.flow_estimator(frame1, frame2)
            flow_backward = self.flow_estimator(frame2, frame1)
        else:
            # Use zero flow as fallback
            flow_forward = torch.zeros(batch_size, 2, height, width, device=frame1.device)
            flow_backward = torch.zeros(batch_size, 2, height, width, device=frame1.device)
        
        # Refine flows
        flow_input = torch.cat([features, flow_forward, flow_backward], dim=1)
        flow_refined = self.flow_refiner(flow_input)
        
        # Combine original and refined flows
        flow_forward_refined = flow_forward + flow_refined
        flow_backward_refined = flow_backward - flow_refined
        
        # Scale flows by interpolation weight
        flow_forward_scaled = flow_forward_refined * alpha
        flow_backward_scaled = flow_backward_refined * (1 - alpha)
        
        # Warp frames
        frame1_warped = self.backwarp(frame1, flow_forward_scaled)
        frame2_warped = self.backwarp(frame2, flow_backward_scaled)
        
        # Estimate occlusion masks
        occlusion_input = torch.cat([features, flow_forward_scaled, flow_backward_scaled], dim=1)
        occlusion_mask = self.occlusion_estimator(occlusion_input)
        
        # Synthesize interpolated frame
        synthesis_input = torch.cat([
            features,
            frame1_warped,
            frame2_warped,
            occlusion_mask
        ], dim=1)
        
        interpolated_frame = self.frame_synthesizer(synthesis_input)
        
        # Apply occlusion-aware blending
        interpolated_frame = (
            interpolated_frame * occlusion_mask +
            frame1_warped * (1 - occlusion_mask) * alpha +
            frame2_warped * (1 - occlusion_mask) * (1 - alpha)
        )
        
        return {
            'interpolated_frame': interpolated_frame,
            'flow_forward': flow_forward_refined,
            'flow_backward': flow_backward_refined,
            'occlusion_mask': occlusion_mask,
            'frame1_warped': frame1_warped,
            'frame2_warped': frame2_warped
        }
    
    def interpolate_multiple_frames(
        self,
        frame1: torch.Tensor,
        frame2: torch.Tensor,
        num_interpolated: int = 1
    ) -> List[torch.Tensor]:
        """Interpolate multiple frames between two input frames.
        
        Args:
            frame1: First input frame.
            frame2: Second input frame.
            num_interpolated: Number of frames to interpolate.
            
        Returns:
            List of interpolated frames.
        """
        interpolated_frames = []
        
        for i in range(1, num_interpolated + 1):
            alpha = i / (num_interpolated + 1)
            result = self.forward(frame1, frame2, alpha)
            interpolated_frames.append(result['interpolated_frame'])
        
        return interpolated_frames
