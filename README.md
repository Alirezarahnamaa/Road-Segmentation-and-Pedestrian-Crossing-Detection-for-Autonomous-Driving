# Road Segmentation and Pedestrian Possible Crossing Point Detection for Autonomous Driving

## Overview
The system uses **Meta's Segment Anything Model 3 (SAM 3)** for both road segmentation and pedestrian detection. A custom IoU-based tracker follows pedestrians across video frames, estimates their movement, and checks whether their foot positions overlap with the segmented road.

*Output of video_0156 from the JAAD dataset:*
<p align="center">
  <img src="images/output.gif" width="700">
</p>

## Key Features

- **Road Segmentation:** Uses SAM 3 text prompts to identify paved and unpaved roads.
- **Image Enhancement:** Applies CLAHE and brightness adjustment.
- **Pedestrian Detection:** Uses SAM 3 to detect pedestrians.
- **Pedestrian Tracking:** Uses a custom IoU-based tracking algorithm.
- **Movement Estimation:** Estimates pedestrian movement direction.
- **Possible Crossing Detection:** Checks pedestrian foot positions against the road mask.
- **Video Output:** Displays and saves annotated video frames.

## System Architecture

The pipeline consists of the following stages:

1. Input video.
2. Image cropping and enhancement.
3. SAM 3-based road segmentation.
4. Road mask filtering and boundary visualization.
5. SAM 3-based pedestrian detection.
6. Bounding-box generation and Non-Maximum Suppression.
7. IoU-based pedestrian tracking.
8. Foot-position and movement analysis.
9. Possible road-crossing identification.
10. Video visualization and output.

## Models and Technologies

| Component | Technology |
|---|---|
| Road segmentation | Meta SAM 3 |
| Pedestrian detection | Meta SAM 3 |
| Object tracking | Custom IoU Tracker |
| Image processing | OpenCV |
| Numerical operations | NumPy |
| Deep learning | PyTorch |
| Image handling | Pillow |

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Alirezarahnamaa/Road-Segmentation-and-Pedestrian-Crossing-Detection-for-Autonomous-Driving.git

cd Road-Segmentation-and-Pedestrian-Crossing-Detection-for-Autonomous-Driving
```

### 2. Install dependencies

```bash
pip install numpy opencv-python torch torchvision Pillow
```

### 3. Install SAM 3

Follow the official installation instructions:

https://github.com/facebookresearch/sam3

```bash
git clone https://github.com/facebookresearch/sam3.git
cd sam3
pip install -e .
```

## Hugging Face Model Setup

SAM 3 requires the pretrained `sam3.pt` checkpoint.

1. Create an account at https://huggingface.co/join
2. Request access to the model at https://huggingface.co/facebook/sam3
3. After approval, create a Read access token at https://huggingface.co/settings/tokens
4. Authenticate in your terminal:

```bash
hf auth login
```

5. Download `sam3.pt` from the SAM 3 model page and save it locally.

### Set the Checkpoint Path

In the `load_models()` function, update:

```python
sam3_model = build_sam3_image_model(
    checkpoint_path=r"path\to\sam3.pt",
    device=DEVICE
)
```

For example:

```python
checkpoint_path=r"./models/sam3.pt"
```

*When you get your token and SAM3 weights, keep your Hugging Face token private and do not upload model weights to GitHub.*

## Configuration

Modify these parameters in `Crossing_Detection.py`:

```python
VIDEO_PATH = r"path\to\input_video.mp4"
OUTPUT_PATH = r"path\to\output.mp4"

SAM_EVERY_N_FRAMES = 1
PERSON_CONFIDENCE = 0.50
PERSON_MIN_MASK_AREA = 80

TRACK_IOU_THRESHOLD = 0.20
TRACK_MAX_AGE = 40
TRACK_HISTORY = 50

ROAD_MASK_THRESHOLD = 0.25
FOOT_ROAD_THRESHOLD = 0.2

size_offset = False
```

These parameters control video paths, segmentation frequency, detection thresholds, tracking, and road-overlap analysis.

## How to Run

After installing the dependencies and setting the video and checkpoint paths, execute:

```bash
python Crossing_Detection.py
```

The processed video is displayed during execution and saved to the configured output path. Press `q` to stop processing.

## Results

The pipeline generates an annotated video containing:

- Road segmentation overlay and boundaries.
- Pedestrian bounding boxes and tracking IDs.
- Detection confidence scores.
- Pedestrian movement directions.
- Road-status labels.
- Frame number and pedestrian statistics.

## Project Structure

```text
project/
│
├── Crossing_Detection.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── models/
│   └── sam3.pt
│
├── videos/
│   └── input_video.mp4
│
└── results/
```

## Technologies

Python | PyTorch | Meta SAM 3 | OpenCV | NumPy | Pillow

## Disclaimer

This project is developed for research and educational purposes in computer vision and autonomous driving. Detected pedestrian-road overlap represents a possible interaction, not a confirmed crossing event. The system is not safety-certified.

## Acknowledgements

- [Meta SAM 3](https://github.com/facebookresearch/sam3)
- [Hugging Face](https://huggingface.co/)
- [OpenCV](https://opencv.org/)
- [PyTorch](https://pytorch.org/)

## Author

**Alireza Rahnama**
