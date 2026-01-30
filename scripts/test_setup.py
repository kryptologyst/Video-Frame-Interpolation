#!/usr/bin/env python3
"""Test script to verify the video frame interpolation setup."""

import torch
import numpy as np
from pathlib import Path

from src.models.superslomo import SuperSloMo
from src.utils.device import get_device, set_seed
from src.utils.video import interpolate_frames_linear


def test_model_creation():
    """Test model creation and basic functionality."""
    print("Testing model creation...")
    
    # Set seed for reproducibility
    set_seed(42)
    
    # Get device
    device = get_device()
    print(f"Using device: {device}")
    
    # Create model
    model = SuperSloMo(
        input_channels=6,
        hidden_channels=32,  # Smaller for testing
        num_layers=2,
        use_optical_flow=True,
        flow_estimation="pwc"
    )
    
    model.to(device)
    model.eval()
    
    print(f"Model created successfully with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Test forward pass
    batch_size = 2
    height, width = 64, 64  # Small size for testing
    
    frame1 = torch.randn(batch_size, 3, height, width, device=device)
    frame2 = torch.randn(batch_size, 3, height, width, device=device)
    
    print("Testing forward pass...")
    with torch.no_grad():
        outputs = model(frame1, frame2, alpha=0.5)
    
    interpolated_frame = outputs['interpolated_frame']
    print(f"Output shape: {interpolated_frame.shape}")
    
    # Verify output shape
    assert interpolated_frame.shape == (batch_size, 3, height, width), \
        f"Expected shape {(batch_size, 3, height, width)}, got {interpolated_frame.shape}"
    
    print("✓ Forward pass test passed!")
    
    return model


def test_video_utils():
    """Test video utility functions."""
    print("\nTesting video utilities...")
    
    # Create dummy frames
    frame1 = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    frame2 = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    
    # Test linear interpolation
    interpolated = interpolate_frames_linear(frame1, frame2, alpha=0.5)
    
    assert interpolated.shape == frame1.shape, \
        f"Expected shape {frame1.shape}, got {interpolated.shape}"
    
    print("✓ Video utilities test passed!")


def test_config_loading():
    """Test configuration loading."""
    print("\nTesting configuration...")
    
    config_path = Path("configs/config.yaml")
    if config_path.exists():
        print("✓ Configuration file found!")
    else:
        print("⚠ Configuration file not found, but this is optional for testing")


def main():
    """Run all tests."""
    print("Video Frame Interpolation - Test Suite")
    print("=" * 50)
    
    try:
        # Test model creation
        model = test_model_creation()
        
        # Test video utilities
        test_video_utils()
        
        # Test configuration
        test_config_loading()
        
        print("\n" + "=" * 50)
        print("✓ All tests passed! The setup is working correctly.")
        print("\nNext steps:")
        print("1. Prepare your video dataset in the 'data/videos/' directory")
        print("2. Run training: python scripts/train.py")
        print("3. Launch demo: python scripts/demo.py")
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
