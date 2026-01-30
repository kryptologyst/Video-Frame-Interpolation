#!/usr/bin/env python3
"""Training script for video frame interpolation."""

import argparse
import os
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from src.data.video_dataset import create_data_loaders
from src.models.superslomo import SuperSloMo
from src.train.trainer import Trainer
from src.utils.device import get_device, set_seed


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Main training function.
    
    Args:
        cfg: Hydra configuration.
    """
    # Set random seed
    set_seed(cfg.seed)
    
    # Get device
    device = get_device(cfg.device)
    print(f"Using device: {device}")
    
    # Create data loaders
    print("Creating data loaders...")
    train_loader, val_loader = create_data_loaders(
        data_path=cfg.data.data_path,
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        frame_size=tuple(cfg.data.frame_size),
        video_length=cfg.data.video_length,
        augmentation=cfg.data.augmentation
    )
    
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")
    
    # Create model
    print("Creating model...")
    model = SuperSloMo(
        input_channels=cfg.model.input_channels,
        hidden_channels=cfg.model.hidden_channels,
        num_layers=cfg.model.num_layers,
        use_optical_flow=cfg.model.use_optical_flow,
        flow_estimation=cfg.model.flow_estimation
    )
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # Create trainer
    print("Creating trainer...")
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=OmegaConf.to_container(cfg, resolve=True),
        device=device
    )
    
    # Start training
    print("Starting training...")
    trainer.train()
    
    # Close trainer
    trainer.close()
    
    print("Training completed!")


if __name__ == "__main__":
    main()
