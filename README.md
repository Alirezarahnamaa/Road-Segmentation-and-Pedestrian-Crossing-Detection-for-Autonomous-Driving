# Road Segmentation and Pedestrian Crossing Detection for Autonomous Driving

## Overview

This project presents a computer vision pipeline for road scene understanding and pedestrian safety analysis in autonomous driving environments.

The system combines **Meta's Segment Anything Model 3 (SAM 3)** and **YOLOv8** to perform road segmentation and pedestrian detection. By integrating road boundary extraction, vanishing point estimation, and pedestrian position analysis, the pipeline identifies pedestrians whose estimated foot positions overlap with the segmented road surface.

The objective is to investigate how vision-based deep learning techniques can contribute to environmental perception and pedestrian safety in autonomous driving systems.

## Key Features

- **Road Segmentation:** Uses SAM 3 with text prompts to identify paved and unpaved road surfaces.
- **Image Enhancement:** Applies HSV histogram equalization and CLAHE to improve image contrast.
- **Road Boundary Extraction:** Estimates the left and right road boundaries from the segmented road mask.
- **Vanishing Point Estimation:** Calculates the intersection of the estimated road boundary lines.
- **Pedestrian Detection:** Uses YOLOv8 to detect pedestrians in the scene.
- **Possible Road Crossing Detection:** Analyzes the pedestrian's estimated foot position and checks its overlap with the segmented road region.
- **Visual Results:** Displays road segmentation masks, road boundaries, vanishing points, and pedestrian detections.

## System Architecture

The pipeline consists of the following stages:

1. Input image frames.
2. Image cropping and enhancement.
3. SAM 3-based road segmentation.
4. Morphological operations and removal of small road regions.
5. Road boundary extraction.
6. Vanishing point estimation.
7. YOLOv8-based pedestrian detection.
8. Pedestrian foot-position analysis.
9. Possible road-crossing identification.
10. Visualization and result summary.

## Models and Technologies

| Component | Technology |
|---|---|
| Road segmentation | Meta SAM 3 |
| Pedestrian detection | YOLOv8n |
| Image processing | OpenCV |
| Numerical operations | NumPy |
| Deep learning | PyTorch |
| Visualization | Matplotlib |
| Image handling | Pillow |

## Installation

### 1. Clone the repository

```bash
git clone [https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git](https://github.com/Alirezarahnamaa/Road-Segmentation-and-Pedestrian-Crossing-Detection-for-Autonomous-Driving.git)
```

### 2. Install dependencies

```bash
pip install numpy opencv-python torch torchvision matplotlib Pillow ultralytics
```

### 3. Install SAM 3

SAM 3 requires a separate installation and model setup.

Follow the official installation instructions:

https://github.com/facebookresearch/sam3

Make sure the required model weights and dependencies are available.

## Input Data

The pipeline processes individual image frames extracted from a video.

The default input directory is:

```python
IMAGE_FOLDER = "/content/videos/6"
```

Modify this path according to your dataset location.

The expected image naming convention is:

```text
videos/
└── 6/
    ├── img_001.jpg
    ├── img_002.jpg
    ├── img_003.jpg
    ├── img_004.jpg
    └── ...
```

The script searches for files matching:

```python
img_*.jpg
```

## Configuration

The following parameters can be modified according to the dataset and application:

```python
IMAGE_FOLDER = "/content/videos/6"

YOLO_MODEL = "yolov8n.pt"

ROAD_PROMPT = "unpaved or paved road"

CONFIDENCE_THRESHOLD = 0.25

MIN_ROAD_AREA = 500
```

### Road Segmentation Prompt

SAM 3 uses a text prompt to identify the road region.

The default prompt is:

```python
ROAD_PROMPT = "unpaved or paved road"
```

Alternative prompts can be explored:

- `road`
- `drivable road surface`

The segmentation quality may vary depending on the prompt and environmental conditions.

### Image Cropping

The pipeline crops the central region of each frame to focus on the relevant road area.

The cropping parameters can be adjusted depending on the camera position, image resolution, and scene.

### Pedestrian Position Analysis

The approximate pedestrian foot position is calculated using the bottom-center of the YOLO bounding box.

A local region around this position is compared with the road segmentation mask.

The current implementation uses:

```python
radius = 8
```

The road overlap ratio is calculated as:

\[
R = \frac{\text{Number of road pixels}}{\text{Total pixels in the local region}}
\]

A pedestrian is classified as being on the road when:

\[
R > 0.4
\]

This indicates a possible pedestrian-road interaction rather than confirmed crossing behavior.

## How to Run

Before executing the pipeline, initialize the SAM 3 model and processor.

The main script expects the following objects to be available:

```python
sam3_model
sam3_processor
```

After loading SAM 3, execute:

```bash
python autonomous_driving_pipeline.py
```

If using Google Colab or Jupyter Notebook, execute the SAM 3 initialization cell first, followed by the pipeline code.

## Results

The pipeline provides the following outputs:

### 1. Road Segmentation

SAM 3 generates a binary mask representing the detected road surface.

### 2. Road Boundary Estimation

The left and right boundaries are estimated from the segmented road mask.

### 3. Vanishing Point Estimation

The intersection of the estimated road boundary lines is used to calculate the vanishing point.

### 4. Pedestrian Detection

YOLOv8 identifies pedestrians and generates bounding boxes around detected persons.

### 5. Possible Road Crossing Detection

The estimated pedestrian foot position is checked against the road segmentation mask to identify possible pedestrian-on-road events.

### 6. Processing Summary

The pipeline reports:

- Total number of processed frames.
- Number of frames containing detected pedestrians.
- Number of frames containing possible road crossings.
- First detected possible road-crossing frame.

## Project Structure

```text
road-segmentation-pedestrian-crossing/
│
├── autonomous_driving_pipeline.py
│
├── README.md
│
├── requirements.txt
│
├── .gitignore
│
└── results/
    └── .gitkeep
```

## Limitations

- Road segmentation performance depends on image quality, lighting conditions, and SAM 3 prompt selection.
- Road boundaries are estimated from the outermost road pixels in each image row and may be affected by segmentation errors.
- Vanishing point estimation assumes that the two estimated road boundaries can be approximated by straight lines.
- Pedestrian detection performance depends on YOLOv8 confidence and visibility.
- The current pedestrian crossing approach uses spatial overlap rather than temporal tracking.
- A pedestrian standing on a road may be classified as a possible road-crossing event even without actual crossing movement.

## Future Improvements

Potential extensions include:

- Temporal pedestrian tracking across consecutive frames.
- Pedestrian trajectory estimation.
- Actual crossing direction and movement analysis.
- Improved road boundary estimation.
- Real-time video processing.
- Integration with additional object detection and scene understanding models.
- Evaluation using annotated datasets and quantitative performance metrics.

## Technologies

Python | PyTorch | Meta SAM 3 | YOLOv8 | OpenCV | NumPy | Matplotlib

## Disclaimer

This project is developed for research and educational purposes in computer vision and autonomous driving perception.

The detected pedestrian-road overlap should not be interpreted as a verified pedestrian crossing event. The system is not safety-certified and should not be used as a standalone component for real-world autonomous vehicle control.

## Acknowledgements

- [Meta SAM 3](https://github.com/facebookresearch/sam3)
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [OpenCV](https://opencv.org/)
- [PyTorch](https://pytorch.org/)

## Author

**Alireza Rahnama**
