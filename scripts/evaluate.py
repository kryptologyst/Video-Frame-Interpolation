#!/usr/bin/env python3
"""Evaluation script for video frame interpolation."""

import argparse
import os
from pathlib import Path

import torch
import hydra
from omegaconf import DictConfig, OmegaConf

from src.data.video_dataset import VideoFrameInterpolationDataset
from src.models.superslomo import SuperSloMo
from src.eval.evaluator import Evaluator
from src.utils.device import get_device, set_seed


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Main evaluation function.
    
    Args:
        cfg: Hydra configuration.
    """
    # Set random seed
    set_seed(cfg.seed)
    
    # Get device
    device = get_device(cfg.device)
    print(f"Using device: {device}")
    
    # Create test dataset
    print("Creating test dataset...")
    test_dataset = VideoFrameInterpolationDataset(
        data_path=cfg.data.data_path,
        video_length=cfg.data.video_length,
        frame_size=tuple(cfg.data.frame_size),
        split="test"
    )
    
    # Create data loader
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=cfg.evaluation.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=True
    )
    
    print(f"Test samples: {len(test_dataset)}")
    
    # Create model
    print("Creating model...")
    model = SuperSloMo(
        input_channels=cfg.model.input_channels,
        hidden_channels=cfg.model.hidden_channels,
        num_layers=cfg.model.num_layers,
        use_optical_flow=cfg.model.use_optical_flow,
        flow_estimation=cfg.model.flow_estimation
    )
    
    # Create evaluator
    print("Creating evaluator...")
    evaluator = Evaluator(
        model=model,
        test_loader=test_loader,
        config=OmegaConf.to_container(cfg, resolve=True),
        device=device
    )
    
    # Run evaluation
    print("Starting evaluation...")
    
    # Check if checkpoint path is provided
    checkpoint_path = cfg.get('checkpoint_path', 'checkpoints/best_model.pth')
    
    if not os.path.exists(checkpoint_path):
        print(f"Warning: Checkpoint not found at {checkpoint_path}")
        print("Running evaluation with random weights...")
        checkpoint_path = None
    
    # Evaluate model
    results = evaluator.evaluate(
        checkpoint_path=checkpoint_path,
        save_results=True,
        output_dir=cfg.output_dir
    )
    
    # Benchmark inference speed
    print("\nBenchmarking inference speed...")
    timing_results = evaluator.benchmark_inference_speed(
        checkpoint_path=checkpoint_path,
        num_runs=100
    )
    
    # Print final results
    print("\n" + "="*60)
    print("FINAL EVALUATION RESULTS")
    print("="*60)
    
    print("\nQuality Metrics:")
    for metric, value in results.items():
        print(f"  {metric.upper()}: {value:.4f}")
    
    print("\nPerformance Metrics:")
    for metric, value in timing_results.items():
        print(f"  {metric.upper()}: {value:.4f}")
    
    print("\nEvaluation completed!")


if __name__ == "__main__":
    main()
