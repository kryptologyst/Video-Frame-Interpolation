"""Streamlit demo for video frame interpolation."""

import os
import tempfile
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image

from src.models.superslomo import SuperSloMo
from src.utils.device import get_device, load_checkpoint
from src.utils.video import read_video_frames, resize_frames, frames_to_tensor, tensor_to_frames


class FrameInterpolationDemo:
    """Streamlit demo for video frame interpolation."""
    
    def __init__(self):
        """Initialize demo."""
        self.device = get_device()
        self.model = None
        self.model_loaded = False
    
    def load_model(self, checkpoint_path: str) -> bool:
        """Load the interpolation model.
        
        Args:
            checkpoint_path: Path to model checkpoint.
            
        Returns:
            True if model loaded successfully.
        """
        try:
            # Initialize model
            self.model = SuperSloMo()
            self.model.to(self.device)
            
            # Load checkpoint
            load_checkpoint(checkpoint_path, self.model, device=self.device)
            
            self.model.eval()
            self.model_loaded = True
            return True
        except Exception as e:
            st.error(f"Failed to load model: {str(e)}")
            return False
    
    def interpolate_frames(
        self,
        frame1: np.ndarray,
        frame2: np.ndarray,
        alpha: float = 0.5
    ) -> np.ndarray:
        """Interpolate between two frames.
        
        Args:
            frame1: First frame.
            frame2: Second frame.
            alpha: Interpolation weight.
            
        Returns:
            Interpolated frame.
        """
        if not self.model_loaded:
            # Fallback to simple linear interpolation
            return self._linear_interpolation(frame1, frame2, alpha)
        
        # Preprocess frames
        frame1_tensor = self._preprocess_frame(frame1)
        frame2_tensor = self._preprocess_frame(frame2)
        
        # Run inference
        with torch.no_grad():
            outputs = self.model(frame1_tensor, frame2_tensor, alpha=alpha)
            interpolated_tensor = outputs['interpolated_frame']
        
        # Postprocess result
        interpolated_frame = self._postprocess_frame(interpolated_tensor)
        
        return interpolated_frame
    
    def interpolate_video(
        self,
        video_path: str,
        output_fps: int = 30,
        interpolation_factor: int = 2
    ) -> str:
        """Interpolate frames in a video.
        
        Args:
            video_path: Path to input video.
            output_fps: Output video FPS.
            interpolation_factor: Factor by which to increase frame rate.
            
        Returns:
            Path to output video.
        """
        # Read video frames
        frames = read_video_frames(video_path)
        
        if len(frames) < 2:
            raise ValueError("Video must have at least 2 frames")
        
        # Interpolate frames
        interpolated_frames = []
        
        for i in range(len(frames) - 1):
            frame1 = frames[i]
            frame2 = frames[i + 1]
            
            # Add original frame
            interpolated_frames.append(frame1)
            
            # Add interpolated frames
            for j in range(1, interpolation_factor):
                alpha = j / interpolation_factor
                interpolated_frame = self.interpolate_frames(frame1, frame2, alpha)
                interpolated_frames.append(interpolated_frame)
        
        # Add last frame
        interpolated_frames.append(frames[-1])
        
        # Save output video
        output_path = self._save_video(interpolated_frames, output_fps)
        
        return output_path
    
    def _preprocess_frame(self, frame: np.ndarray) -> torch.Tensor:
        """Preprocess frame for model input.
        
        Args:
            frame: Input frame.
            
        Returns:
            Preprocessed tensor.
        """
        # Resize frame
        frame_resized = cv2.resize(frame, (256, 256))
        
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
        
        # Normalize to [0, 1]
        frame_normalized = frame_rgb.astype(np.float32) / 255.0
        
        # Convert to tensor
        frame_tensor = torch.from_numpy(frame_normalized).permute(2, 0, 1).unsqueeze(0)
        frame_tensor = frame_tensor.to(self.device)
        
        return frame_tensor
    
    def _postprocess_frame(self, tensor: torch.Tensor) -> np.ndarray:
        """Postprocess model output.
        
        Args:
            tensor: Model output tensor.
            
        Returns:
            Postprocessed frame.
        """
        # Convert to numpy
        frame = tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
        
        # Denormalize
        frame = np.clip(frame * 255.0, 0, 255).astype(np.uint8)
        
        # Convert RGB to BGR
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        
        return frame_bgr
    
    def _linear_interpolation(
        self,
        frame1: np.ndarray,
        frame2: np.ndarray,
        alpha: float
    ) -> np.ndarray:
        """Simple linear interpolation fallback.
        
        Args:
            frame1: First frame.
            frame2: Second frame.
            alpha: Interpolation weight.
            
        Returns:
            Interpolated frame.
        """
        return cv2.addWeighted(frame1, 1 - alpha, frame2, alpha, 0)
    
    def _save_video(self, frames: list, fps: int) -> str:
        """Save frames as video.
        
        Args:
            frames: List of frames.
            fps: Frames per second.
            
        Returns:
            Path to saved video.
        """
        # Create temporary file
        temp_file = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False)
        temp_path = temp_file.name
        temp_file.close()
        
        # Write video
        height, width = frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(temp_path, fourcc, fps, (width, height))
        
        for frame in frames:
            out.write(frame)
        
        out.release()
        
        return temp_path


def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="Video Frame Interpolation Demo",
        page_icon="🎬",
        layout="wide"
    )
    
    st.title("🎬 Video Frame Interpolation Demo")
    st.markdown("Generate smooth slow-motion effects using AI-powered frame interpolation")
    
    # Initialize demo
    demo = FrameInterpolationDemo()
    
    # Sidebar for model loading
    st.sidebar.header("Model Configuration")
    
    # Model checkpoint selection
    checkpoint_path = st.sidebar.text_input(
        "Model Checkpoint Path",
        value="checkpoints/best_model.pth",
        help="Path to the trained model checkpoint"
    )
    
    if st.sidebar.button("Load Model"):
        if os.path.exists(checkpoint_path):
            with st.spinner("Loading model..."):
                success = demo.load_model(checkpoint_path)
                if success:
                    st.sidebar.success("Model loaded successfully!")
                else:
                    st.sidebar.error("Failed to load model")
        else:
            st.sidebar.error("Checkpoint file not found")
    
    # Demo mode selection
    st.sidebar.header("Demo Mode")
    demo_mode = st.sidebar.selectbox(
        "Select Demo Mode",
        ["Single Frame Interpolation", "Video Interpolation"]
    )
    
    if demo_mode == "Single Frame Interpolation":
        single_frame_demo(demo)
    else:
        video_interpolation_demo(demo)


def single_frame_demo(demo: FrameInterpolationDemo):
    """Single frame interpolation demo."""
    st.header("Single Frame Interpolation")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Input Frames")
        
        # File upload
        uploaded_files = st.file_uploader(
            "Upload two consecutive frames",
            type=['png', 'jpg', 'jpeg'],
            accept_multiple_files=True,
            help="Upload two consecutive frames from a video"
        )
        
        if uploaded_files and len(uploaded_files) >= 2:
            # Load images
            frame1 = np.array(Image.open(uploaded_files[0]))
            frame2 = np.array(Image.open(uploaded_files[1]))
            
            # Display frames
            st.image(frame1, caption="Frame 1", use_column_width=True)
            st.image(frame2, caption="Frame 2", use_column_width=True)
            
            # Interpolation controls
            st.subheader("Interpolation Controls")
            alpha = st.slider(
                "Interpolation Weight",
                min_value=0.0,
                max_value=1.0,
                value=0.5,
                step=0.1,
                help="0.0 = Frame 1, 1.0 = Frame 2"
            )
            
            if st.button("Generate Interpolated Frame"):
                with st.spinner("Generating interpolated frame..."):
                    interpolated_frame = demo.interpolate_frames(frame1, frame2, alpha)
                    
                    with col2:
                        st.subheader("Result")
                        st.image(interpolated_frame, caption=f"Interpolated Frame (α={alpha})", use_column_width=True)
                        
                        # Download button
                        result_image = Image.fromarray(interpolated_frame)
                        st.download_button(
                            label="Download Result",
                            data=cv2.imencode('.png', interpolated_frame)[1].tobytes(),
                            file_name=f"interpolated_frame_alpha_{alpha:.1f}.png",
                            mime="image/png"
                        )
    
    else:
        st.info("Please upload two consecutive frames to get started")


def video_interpolation_demo(demo: FrameInterpolationDemo):
    """Video interpolation demo."""
    st.header("Video Interpolation")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Input Video")
        
        # Video upload
        uploaded_video = st.file_uploader(
            "Upload a video file",
            type=['mp4', 'avi', 'mov', 'mkv'],
            help="Upload a video file for frame interpolation"
        )
        
        if uploaded_video:
            # Save uploaded video
            temp_video_path = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False)
            temp_video_path.write(uploaded_video.read())
            temp_video_path.close()
            
            # Display video info
            st.video(uploaded_video)
            
            # Interpolation settings
            st.subheader("Interpolation Settings")
            
            interpolation_factor = st.selectbox(
                "Interpolation Factor",
                options=[2, 3, 4, 5],
                index=0,
                help="Factor by which to increase frame rate"
            )
            
            output_fps = st.slider(
                "Output FPS",
                min_value=15,
                max_value=60,
                value=30,
                step=5,
                help="Frames per second for output video"
            )
            
            if st.button("Generate Interpolated Video"):
                with st.spinner("Processing video..."):
                    try:
                        output_path = demo.interpolate_video(
                            temp_video_path.name,
                            output_fps,
                            interpolation_factor
                        )
                        
                        with col2:
                            st.subheader("Result")
                            
                            # Display result video
                            with open(output_path, 'rb') as f:
                                st.video(f.read())
                            
                            # Download button
                            with open(output_path, 'rb') as f:
                                st.download_button(
                                    label="Download Interpolated Video",
                                    data=f.read(),
                                    file_name=f"interpolated_video_{interpolation_factor}x.mp4",
                                    mime="video/mp4"
                                )
                        
                        # Cleanup
                        os.unlink(temp_video_path.name)
                        os.unlink(output_path)
                        
                    except Exception as e:
                        st.error(f"Error processing video: {str(e)}")
    
    else:
        st.info("Please upload a video file to get started")


if __name__ == "__main__":
    main()
