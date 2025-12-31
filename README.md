# yolo-cam-detector
yo dog I heard you hate ai so I used ai to make ai draw boxes around ai cameras 


# Camera Detection Tool

This repository contains tools to identify cameras in images using open-vocabulary object detection (YOLO-World).

## Prerequisites

- Python 3.10+
- `uv` (for dependency management)

## Installation

1. Initialize the environment and install dependencies:
   
   **Using uv (Recommended):**
   ```bash
   uv sync
   ```

   **Using pip:**
   ```bash
   pip install -r requirements.txt
   ```

## usage

### 1. Detect Cameras

Uses YOLO-World (v8x) to detect cameras, security cameras, and related equipment.

```bash
uv run python detect_cameras.py [ARGS]
```

#### Arguments
- `--input-dir`: Directory containing images to scan (default: `.`)
- `--output-dir`: Directory to save annotated images (default: `annotated`)
- `--conf`: Confidence threshold (default: `0.05`)
- `--test-one`: Run on a single valid image for testing.

#### Example
Run on `my_images` with low confidence threshold:
```bash
uv run python detect_cameras.py --input-dir /path/to/images --output-dir /path/to/output --conf 0.05
```

## Model Details
- **Model**: `yolov8x-worldv2.pt`
- **Classes**: `camera`, `security camera`, `surveillance camera`, `webcam`, `lens`, `digital camera`, `camera lens`, `optical sensor`, `cctv`
- **Hardware**: Runs on CPU by default to avoid legacy CUDA incompatibility.
