#!/usr/bin/env python3
"""Demo script for video frame interpolation."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    """Main demo function."""
    parser = argparse.ArgumentParser(description="Launch video frame interpolation demo")
    parser.add_argument(
        "--port",
        type=int,
        default=8501,
        help="Port to run the demo on"
    )
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Host to run the demo on"
    )
    
    args = parser.parse_args()
    
    # Get demo directory
    demo_dir = Path(__file__).parent.parent / "demo"
    app_path = demo_dir / "app.py"
    
    if not app_path.exists():
        print(f"Error: Demo app not found at {app_path}")
        sys.exit(1)
    
    # Launch Streamlit app
    print(f"Launching demo on http://{args.host}:{args.port}")
    print("Press Ctrl+C to stop the demo")
    
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run",
            str(app_path),
            "--server.port", str(args.port),
            "--server.address", args.host
        ])
    except KeyboardInterrupt:
        print("\nDemo stopped by user")
    except Exception as e:
        print(f"Error running demo: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
