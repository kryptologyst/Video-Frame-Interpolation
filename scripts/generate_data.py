#!/usr/bin/env python3
"""Generate synthetic video data for testing."""

import argparse
import os
from pathlib import Path

import cv2
import numpy as np


def generate_synthetic_video(
    output_path: str,
    num_frames: int = 30,
    width: int = 256,
    height: int = 256,
    fps: int = 30
):
    """Generate a synthetic video with moving objects.
    
    Args:
        output_path: Path to save the video.
        num_frames: Number of frames to generate.
        width: Video width.
        height: Video height.
        fps: Frames per second.
    """
    # Create output directory
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    print(f"Generating synthetic video: {output_path}")
    print(f"Resolution: {width}x{height}, Frames: {num_frames}, FPS: {fps}")
    
    for frame_idx in range(num_frames):
        # Create frame
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Add background gradient
        for y in range(height):
            for x in range(width):
                frame[y, x] = [
                    int(50 + 100 * y / height),  # Red gradient
                    int(50 + 100 * x / width),    # Green gradient
                    int(100 + 50 * (x + y) / (width + height))  # Blue gradient
                ]
        
        # Add moving circles
        t = frame_idx / num_frames
        
        # Circle 1: Moving horizontally
        x1 = int(width * 0.2 + width * 0.6 * t)
        y1 = int(height * 0.3)
        cv2.circle(frame, (x1, y1), 20, (255, 100, 100), -1)
        
        # Circle 2: Moving vertically
        x2 = int(width * 0.7)
        y2 = int(height * 0.2 + height * 0.6 * t)
        cv2.circle(frame, (x2, y2), 15, (100, 255, 100), -1)
        
        # Circle 3: Moving diagonally
        x3 = int(width * 0.1 + width * 0.8 * t)
        y3 = int(height * 0.1 + height * 0.8 * t)
        cv2.circle(frame, (x3, y3), 25, (100, 100, 255), -1)
        
        # Add moving rectangle
        rect_x = int(width * 0.5 + width * 0.3 * np.sin(2 * np.pi * t))
        rect_y = int(height * 0.5 + height * 0.2 * np.cos(2 * np.pi * t))
        cv2.rectangle(frame, (rect_x - 15, rect_y - 10), (rect_x + 15, rect_y + 10), (255, 255, 100), -1)
        
        # Add some noise
        noise = np.random.randint(0, 30, (height, width, 3), dtype=np.uint8)
        frame = cv2.add(frame, noise)
        
        # Write frame
        out.write(frame)
    
    # Release video writer
    out.release()
    
    print(f"✓ Generated video: {output_path}")


def generate_dataset(
    output_dir: str = "data/videos",
    num_videos: int = 10,
    frames_per_video: int = 30
):
    """Generate a synthetic dataset for testing.
    
    Args:
        output_dir: Output directory for videos.
        num_videos: Number of videos to generate.
        frames_per_video: Number of frames per video.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"Generating synthetic dataset in: {output_dir}")
    print(f"Videos: {num_videos}, Frames per video: {frames_per_video}")
    
    for i in range(num_videos):
        video_path = output_path / f"synthetic_video_{i:03d}.mp4"
        generate_synthetic_video(
            str(video_path),
            num_frames=frames_per_video,
            width=256,
            height=256,
            fps=30
        )
    
    print(f"✓ Generated {num_videos} synthetic videos")
    
    # Create a simple annotation file
    annotation_data = {
        "videos": [
            {
                "video_path": f"synthetic_video_{i:03d}.mp4",
                "num_frames": frames_per_video,
                "resolution": [256, 256],
                "fps": 30
            }
            for i in range(num_videos)
        ]
    }
    
    import json
    annotation_path = output_path / "annotations.json"
    with open(annotation_path, 'w') as f:
        json.dump(annotation_data, f, indent=2)
    
    print(f"✓ Created annotation file: {annotation_path}")


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Generate synthetic video data for testing")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/videos",
        help="Output directory for videos"
    )
    parser.add_argument(
        "--num_videos",
        type=int,
        default=10,
        help="Number of videos to generate"
    )
    parser.add_argument(
        "--frames_per_video",
        type=int,
        default=30,
        help="Number of frames per video"
    )
    
    args = parser.parse_args()
    
    generate_dataset(
        output_dir=args.output_dir,
        num_videos=args.num_videos,
        frames_per_video=args.frames_per_video
    )


if __name__ == "__main__":
    main()
