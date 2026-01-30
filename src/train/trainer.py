"""Training framework for video frame interpolation."""

import os
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from ..utils.device import get_device, save_checkpoint, load_checkpoint
from ..layers.losses import FrameInterpolationLoss
from ..eval.metrics import FrameInterpolationMetrics, MetricsAggregator


class Trainer:
    """Trainer for video frame interpolation models."""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: Dict,
        device: Optional[torch.device] = None
    ):
        """Initialize trainer.
        
        Args:
            model: Model to train.
            train_loader: Training data loader.
            val_loader: Validation data loader.
            config: Training configuration.
            device: Device to train on.
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device or get_device()
        
        # Move model to device
        self.model.to(self.device)
        
        # Initialize optimizer
        self.optimizer = self._create_optimizer()
        
        # Initialize scheduler
        self.scheduler = self._create_scheduler()
        
        # Initialize loss function
        self.criterion = FrameInterpolationLoss(
            reconstruction_weight=config.get('loss_weights', {}).get('reconstruction', 1.0),
            perceptual_weight=config.get('loss_weights', {}).get('perceptual', 0.1),
            temporal_consistency_weight=config.get('loss_weights', {}).get('temporal_consistency', 0.1),
            optical_flow_weight=config.get('loss_weights', {}).get('optical_flow', 0.05)
        )
        
        # Initialize metrics
        self.metrics = FrameInterpolationMetrics(self.device)
        
        # Initialize logging
        self.writer = None
        if config.get('use_tensorboard', True):
            log_dir = Path(config.get('log_dir', 'logs'))
            log_dir.mkdir(parents=True, exist_ok=True)
            self.writer = SummaryWriter(log_dir)
        
        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.train_losses = []
        self.val_losses = []
        
        # Mixed precision training
        self.scaler = torch.cuda.amp.GradScaler() if config.get('mixed_precision', True) else None
    
    def _create_optimizer(self) -> optim.Optimizer:
        """Create optimizer.
        
        Returns:
            Optimizer instance.
        """
        optimizer_config = self.config.get('optimizer', {})
        optimizer_name = optimizer_config.get('name', 'adamw')
        
        if optimizer_name == 'adamw':
            return optim.AdamW(
                self.model.parameters(),
                lr=self.config.get('learning_rate', 1e-4),
                weight_decay=self.config.get('weight_decay', 1e-4),
                betas=optimizer_config.get('betas', [0.9, 0.999]),
                eps=optimizer_config.get('eps', 1e-8)
            )
        elif optimizer_name == 'adam':
            return optim.Adam(
                self.model.parameters(),
                lr=self.config.get('learning_rate', 1e-4),
                weight_decay=self.config.get('weight_decay', 1e-4),
                betas=optimizer_config.get('betas', [0.9, 0.999]),
                eps=optimizer_config.get('eps', 1e-8)
            )
        elif optimizer_name == 'sgd':
            return optim.SGD(
                self.model.parameters(),
                lr=self.config.get('learning_rate', 1e-4),
                weight_decay=self.config.get('weight_decay', 1e-4),
                momentum=optimizer_config.get('momentum', 0.9)
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")
    
    def _create_scheduler(self) -> Optional[optim.lr_scheduler._LRScheduler]:
        """Create learning rate scheduler.
        
        Returns:
            Scheduler instance or None.
        """
        scheduler_config = self.config.get('scheduler', {})
        scheduler_name = scheduler_config.get('name', 'cosine')
        
        if scheduler_name == 'cosine':
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.get('epochs', 100),
                eta_min=scheduler_config.get('min_lr', 1e-6)
            )
        elif scheduler_name == 'step':
            return optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=scheduler_config.get('step_size', 30),
                gamma=scheduler_config.get('gamma', 0.1)
            )
        elif scheduler_name == 'plateau':
            return optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=scheduler_config.get('factor', 0.5),
                patience=scheduler_config.get('patience', 10)
            )
        else:
            return None
    
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch.
        
        Returns:
            Dictionary of training metrics.
        """
        self.model.train()
        aggregator = MetricsAggregator()
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}")
        
        for batch_idx, batch in enumerate(pbar):
            # Move batch to device
            input_frames = batch['input_frames'].to(self.device)
            target_frame = batch['target_frame'].to(self.device)
            
            # Extract frame1 and frame2
            frame1 = input_frames[:, 0]  # First frame
            frame2 = input_frames[:, 1]  # Second frame
            
            # Forward pass
            self.optimizer.zero_grad()
            
            if self.scaler is not None:
                with torch.cuda.amp.autocast():
                    outputs = self.model(frame1, frame2, alpha=0.5)
                    losses = self.criterion(
                        outputs['interpolated_frame'],
                        target_frame,
                        frame1,
                        frame2,
                        outputs.get('flow_forward'),
                        outputs.get('flow_backward'),
                        outputs.get('occlusion_mask')
                    )
                
                # Backward pass with mixed precision
                self.scaler.scale(losses['total_loss']).backward()
                
                # Gradient clipping
                if self.config.get('gradient_clip_norm'):
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config['gradient_clip_norm']
                    )
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(frame1, frame2, alpha=0.5)
                losses = self.criterion(
                    outputs['interpolated_frame'],
                    target_frame,
                    frame1,
                    frame2,
                    outputs.get('flow_forward'),
                    outputs.get('flow_backward'),
                    outputs.get('occlusion_mask')
                )
                
                # Backward pass
                losses['total_loss'].backward()
                
                # Gradient clipping
                if self.config.get('gradient_clip_norm'):
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config['gradient_clip_norm']
                    )
                
                self.optimizer.step()
            
            # Update metrics
            aggregator.update(losses)
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f"{losses['total_loss'].item():.4f}",
                'psnr': f"{losses.get('psnr', 0):.2f}"
            })
            
            # Log to tensorboard
            if self.writer and batch_idx % self.config.get('log_frequency', 100) == 0:
                global_step = self.current_epoch * len(self.train_loader) + batch_idx
                for key, value in losses.items():
                    self.writer.add_scalar(f'train/{key}', value.item(), global_step)
        
        return aggregator.compute_averages()
    
    def validate(self) -> Dict[str, float]:
        """Validate the model.
        
        Returns:
            Dictionary of validation metrics.
        """
        self.model.eval()
        aggregator = MetricsAggregator()
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc="Validation")
            
            for batch in pbar:
                # Move batch to device
                input_frames = batch['input_frames'].to(self.device)
                target_frame = batch['target_frame'].to(self.device)
                
                # Extract frame1 and frame2
                frame1 = input_frames[:, 0]
                frame2 = input_frames[:, 1]
                
                # Forward pass
                outputs = self.model(frame1, frame2, alpha=0.5)
                
                # Compute losses
                losses = self.criterion(
                    outputs['interpolated_frame'],
                    target_frame,
                    frame1,
                    frame2,
                    outputs.get('flow_forward'),
                    outputs.get('flow_backward'),
                    outputs.get('occlusion_mask')
                )
                
                # Compute evaluation metrics
                eval_metrics = self.metrics.compute_all_metrics(
                    outputs['interpolated_frame'],
                    target_frame,
                    frame1,
                    frame2,
                    alpha=0.5
                )
                
                # Combine losses and metrics
                all_metrics = {**losses, **eval_metrics}
                aggregator.update(all_metrics)
                
                # Update progress bar
                pbar.set_postfix({
                    'loss': f"{losses['total_loss'].item():.4f}",
                    'psnr': f"{eval_metrics.get('psnr', 0):.2f}"
                })
        
        return aggregator.compute_averages()
    
    def train(self, start_epoch: int = 0) -> None:
        """Train the model.
        
        Args:
            start_epoch: Starting epoch (for resuming training).
        """
        self.current_epoch = start_epoch
        
        for epoch in range(start_epoch, self.config.get('epochs', 100)):
            self.current_epoch = epoch
            
            # Train for one epoch
            train_metrics = self.train_epoch()
            self.train_losses.append(train_metrics.get('total_loss', 0))
            
            # Validate
            val_metrics = self.validate()
            self.val_losses.append(val_metrics.get('total_loss', 0))
            
            # Update scheduler
            if self.scheduler is not None:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics.get('total_loss', 0))
                else:
                    self.scheduler.step()
            
            # Log epoch metrics
            print(f"Epoch {epoch}:")
            print(f"  Train Loss: {train_metrics.get('total_loss', 0):.4f}")
            print(f"  Val Loss: {val_metrics.get('total_loss', 0):.4f}")
            print(f"  Val PSNR: {val_metrics.get('psnr', 0):.2f}")
            print(f"  Val SSIM: {val_metrics.get('ssim', 0):.4f}")
            
            # Log to tensorboard
            if self.writer:
                self.writer.add_scalar('epoch/train_loss', train_metrics.get('total_loss', 0), epoch)
                self.writer.add_scalar('epoch/val_loss', val_metrics.get('total_loss', 0), epoch)
                self.writer.add_scalar('epoch/val_psnr', val_metrics.get('psnr', 0), epoch)
                self.writer.add_scalar('epoch/val_ssim', val_metrics.get('ssim', 0), epoch)
                self.writer.add_scalar('epoch/learning_rate', self.optimizer.param_groups[0]['lr'], epoch)
            
            # Save checkpoint
            if epoch % self.config.get('save_frequency', 10) == 0:
                self._save_checkpoint(epoch, val_metrics.get('total_loss', 0))
            
            # Save best model
            if val_metrics.get('total_loss', 0) < self.best_val_loss:
                self.best_val_loss = val_metrics.get('total_loss', 0)
                self._save_checkpoint(epoch, val_metrics.get('total_loss', 0), is_best=True)
    
    def _save_checkpoint(
        self,
        epoch: int,
        val_loss: float,
        is_best: bool = False
    ) -> None:
        """Save model checkpoint.
        
        Args:
            epoch: Current epoch.
            val_loss: Validation loss.
            is_best: Whether this is the best model.
        """
        checkpoint_dir = Path(self.config.get('checkpoint_dir', 'checkpoints'))
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        checkpoint_data = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_loss': val_loss,
            'config': self.config
        }
        
        if self.scheduler is not None:
            checkpoint_data['scheduler_state_dict'] = self.scheduler.state_dict()
        
        # Save regular checkpoint
        checkpoint_path = checkpoint_dir / f'checkpoint_epoch_{epoch}.pth'
        torch.save(checkpoint_data, checkpoint_path)
        
        # Save best checkpoint
        if is_best:
            best_path = checkpoint_dir / 'best_model.pth'
            torch.save(checkpoint_data, best_path)
            print(f"New best model saved with validation loss: {val_loss:.4f}")
    
    def load_checkpoint(self, checkpoint_path: str) -> None:
        """Load model checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file.
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if 'scheduler_state_dict' in checkpoint and self.scheduler is not None:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.current_epoch = checkpoint.get('epoch', 0)
        self.best_val_loss = checkpoint.get('val_loss', float('inf'))
        
        print(f"Loaded checkpoint from epoch {self.current_epoch}")
    
    def close(self) -> None:
        """Close trainer and cleanup resources."""
        if self.writer:
            self.writer.close()
