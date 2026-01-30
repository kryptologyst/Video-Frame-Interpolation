"""Evaluation framework for video frame interpolation."""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..utils.device import get_device, load_checkpoint
from ..eval.metrics import FrameInterpolationMetrics, MetricsAggregator
from ..utils.video import tensor_to_frames, write_video_frames


class Evaluator:
    """Evaluator for video frame interpolation models."""
    
    def __init__(
        self,
        model: nn.Module,
        test_loader: DataLoader,
        config: Dict,
        device: Optional[torch.device] = None
    ):
        """Initialize evaluator.
        
        Args:
            model: Model to evaluate.
            test_loader: Test data loader.
            config: Evaluation configuration.
            device: Device to evaluate on.
        """
        self.model = model
        self.test_loader = test_loader
        self.config = config
        self.device = device or get_device()
        
        # Move model to device
        self.model.to(self.device)
        self.model.eval()
        
        # Initialize metrics
        self.metrics = FrameInterpolationMetrics(self.device)
        
        # Evaluation results
        self.results = {}
    
    def evaluate(
        self,
        checkpoint_path: Optional[str] = None,
        save_results: bool = True,
        output_dir: Optional[str] = None
    ) -> Dict[str, float]:
        """Evaluate the model.
        
        Args:
            checkpoint_path: Path to model checkpoint.
            save_results: Whether to save evaluation results.
            output_dir: Directory to save results.
            
        Returns:
            Dictionary of evaluation metrics.
        """
        # Load checkpoint if provided
        if checkpoint_path:
            self.load_checkpoint(checkpoint_path)
        
        # Initialize aggregator
        aggregator = MetricsAggregator()
        
        # Evaluation loop
        print("Starting evaluation...")
        with torch.no_grad():
            pbar = tqdm(self.test_loader, desc="Evaluating")
            
            for batch_idx, batch in enumerate(pbar):
                # Move batch to device
                input_frames = batch['input_frames'].to(self.device)
                target_frame = batch['target_frame'].to(self.device)
                
                # Extract frame1 and frame2
                frame1 = input_frames[:, 0]
                frame2 = input_frames[:, 1]
                
                # Forward pass
                outputs = self.model(frame1, frame2, alpha=0.5)
                
                # Compute metrics
                batch_metrics = self.metrics.compute_all_metrics(
                    outputs['interpolated_frame'],
                    target_frame,
                    frame1,
                    frame2,
                    alpha=0.5
                )
                
                # Update aggregator
                aggregator.update(batch_metrics)
                
                # Update progress bar
                pbar.set_postfix({
                    'psnr': f"{batch_metrics.get('psnr', 0):.2f}",
                    'ssim': f"{batch_metrics.get('ssim', 0):.4f}"
                })
                
                # Save sample results
                if save_results and batch_idx < 5:  # Save first 5 batches
                    self._save_sample_results(
                        batch, outputs, batch_idx, output_dir
                    )
        
        # Compute final metrics
        final_metrics = aggregator.compute_averages()
        self.results = final_metrics
        
        # Print results
        print("\nEvaluation Results:")
        print("=" * 50)
        for metric, value in final_metrics.items():
            print(f"{metric.upper()}: {value:.4f}")
        
        # Save results to file
        if save_results:
            self._save_evaluation_results(final_metrics, output_dir)
        
        return final_metrics
    
    def evaluate_multiple_interpolations(
        self,
        checkpoint_path: Optional[str] = None,
        num_interpolations: int = 3
    ) -> Dict[str, List[float]]:
        """Evaluate model with multiple interpolation weights.
        
        Args:
            checkpoint_path: Path to model checkpoint.
            num_interpolations: Number of interpolation weights to test.
            
        Returns:
            Dictionary of metrics for different interpolation weights.
        """
        # Load checkpoint if provided
        if checkpoint_path:
            self.load_checkpoint(checkpoint_path)
        
        # Test different interpolation weights
        alphas = [i / (num_interpolations + 1) for i in range(1, num_interpolations + 1)]
        results = {f'alpha_{alpha:.2f}': {} for alpha in alphas}
        
        for alpha in alphas:
            print(f"Evaluating with alpha = {alpha:.2f}")
            
            aggregator = MetricsAggregator()
            
            with torch.no_grad():
                for batch in tqdm(self.test_loader, desc=f"Alpha {alpha:.2f}"):
                    # Move batch to device
                    input_frames = batch['input_frames'].to(self.device)
                    target_frame = batch['target_frame'].to(self.device)
                    
                    # Extract frame1 and frame2
                    frame1 = input_frames[:, 0]
                    frame2 = input_frames[:, 1]
                    
                    # Forward pass
                    outputs = self.model(frame1, frame2, alpha=alpha)
                    
                    # Compute metrics
                    batch_metrics = self.metrics.compute_all_metrics(
                        outputs['interpolated_frame'],
                        target_frame,
                        frame1,
                        frame2,
                        alpha=alpha
                    )
                    
                    # Update aggregator
                    aggregator.update(batch_metrics)
            
            # Store results
            results[f'alpha_{alpha:.2f}'] = aggregator.compute_averages()
        
        return results
    
    def benchmark_inference_speed(
        self,
        checkpoint_path: Optional[str] = None,
        num_runs: int = 100
    ) -> Dict[str, float]:
        """Benchmark inference speed.
        
        Args:
            checkpoint_path: Path to model checkpoint.
            num_runs: Number of runs for benchmarking.
            
        Returns:
            Dictionary of timing metrics.
        """
        # Load checkpoint if provided
        if checkpoint_path:
            self.load_checkpoint(checkpoint_path)
        
        # Get a sample batch
        sample_batch = next(iter(self.test_loader))
        input_frames = sample_batch['input_frames'].to(self.device)
        frame1 = input_frames[:, 0]
        frame2 = input_frames[:, 1]
        
        # Warmup
        print("Warming up...")
        with torch.no_grad():
            for _ in range(10):
                _ = self.model(frame1, frame2, alpha=0.5)
        
        # Benchmark
        print(f"Benchmarking inference speed ({num_runs} runs)...")
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        
        import time
        start_time = time.time()
        
        with torch.no_grad():
            for _ in tqdm(range(num_runs), desc="Benchmarking"):
                _ = self.model(frame1, frame2, alpha=0.5)
        
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        end_time = time.time()
        
        # Compute metrics
        total_time = end_time - start_time
        avg_time_per_batch = total_time / num_runs
        fps = 1.0 / avg_time_per_batch
        
        timing_metrics = {
            'total_time': total_time,
            'avg_time_per_batch': avg_time_per_batch,
            'fps': fps
        }
        
        print(f"Inference Speed Results:")
        print(f"  Average time per batch: {avg_time_per_batch:.4f}s")
        print(f"  FPS: {fps:.2f}")
        
        return timing_metrics
    
    def load_checkpoint(self, checkpoint_path: str) -> None:
        """Load model checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file.
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)
        
        print(f"Loaded checkpoint from {checkpoint_path}")
    
    def _save_sample_results(
        self,
        batch: Dict,
        outputs: Dict,
        batch_idx: int,
        output_dir: Optional[str]
    ) -> None:
        """Save sample evaluation results.
        
        Args:
            batch: Input batch.
            outputs: Model outputs.
            batch_idx: Batch index.
            output_dir: Output directory.
        """
        if output_dir is None:
            output_dir = self.config.get('output_dir', 'outputs')
        
        output_path = Path(output_dir) / 'evaluation_samples'
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Convert tensors to frames
        frame1 = tensor_to_frames(batch['input_frames'][:, 0])
        frame2 = tensor_to_frames(batch['input_frames'][:, 1])
        target = tensor_to_frames(batch['target_frame'])
        predicted = tensor_to_frames(outputs['interpolated_frame'])
        
        # Save frames
        for i in range(len(frame1)):
            sample_dir = output_path / f'batch_{batch_idx}_sample_{i}'
            sample_dir.mkdir(exist_ok=True)
            
            # Save individual frames
            import cv2
            cv2.imwrite(str(sample_dir / 'frame1.png'), frame1[i])
            cv2.imwrite(str(sample_dir / 'frame2.png'), frame2[i])
            cv2.imwrite(str(sample_dir / 'target.png'), target[i])
            cv2.imwrite(str(sample_dir / 'predicted.png'), predicted[i])
            
            # Create side-by-side comparison
            comparison = self._create_comparison_image(
                frame1[i], frame2[i], target[i], predicted[i]
            )
            cv2.imwrite(str(sample_dir / 'comparison.png'), comparison)
    
    def _create_comparison_image(
        self,
        frame1,
        frame2,
        target,
        predicted
    ) -> 'np.ndarray':
        """Create side-by-side comparison image.
        
        Args:
            frame1: First input frame.
            frame2: Second input frame.
            target: Ground truth target frame.
            predicted: Predicted frame.
            
        Returns:
            Comparison image.
        """
        import cv2
        import numpy as np
        
        # Resize frames to same size
        height, width = target.shape[:2]
        frame1_resized = cv2.resize(frame1, (width, height))
        frame2_resized = cv2.resize(frame2, (width, height))
        
        # Create comparison grid
        top_row = np.hstack([frame1_resized, frame2_resized])
        bottom_row = np.hstack([target, predicted])
        comparison = np.vstack([top_row, bottom_row])
        
        # Add labels
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        color = (255, 255, 255)
        thickness = 2
        
        cv2.putText(comparison, 'Frame 1', (10, 30), font, font_scale, color, thickness)
        cv2.putText(comparison, 'Frame 2', (width + 10, 30), font, font_scale, color, thickness)
        cv2.putText(comparison, 'Target', (10, height + 30), font, font_scale, color, thickness)
        cv2.putText(comparison, 'Predicted', (width + 10, height + 30), font, font_scale, color, thickness)
        
        return comparison
    
    def _save_evaluation_results(
        self,
        results: Dict[str, float],
        output_dir: Optional[str]
    ) -> None:
        """Save evaluation results to file.
        
        Args:
            results: Evaluation results.
            output_dir: Output directory.
        """
        if output_dir is None:
            output_dir = self.config.get('output_dir', 'outputs')
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save as JSON
        import json
        results_file = output_path / 'evaluation_results.json'
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        # Save as text
        results_text_file = output_path / 'evaluation_results.txt'
        with open(results_text_file, 'w') as f:
            f.write("Video Frame Interpolation Evaluation Results\n")
            f.write("=" * 50 + "\n\n")
            for metric, value in results.items():
                f.write(f"{metric.upper()}: {value:.4f}\n")
        
        print(f"Evaluation results saved to {output_path}")
