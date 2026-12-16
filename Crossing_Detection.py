from datetime import datetime
import cv2
import torch
import numpy as np
from PIL import Image
from pathlib import Path
from collections import defaultdict, deque

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor



OUTPUT_PATH = r"...\SAMoutput_crossing_detection.mp4"
VIDEO_PATH = r"...\input_video.mp4"

SAM_EVERY_N_FRAMES = 1
n = 1
size_offset = False  # Set to True to use a cropped region
PERSON_CONFIDENCE = 0.50
PERSON_MIN_MASK_AREA = 80
TRACK_IOU_THRESHOLD = 0.20
TRACK_MAX_AGE = 40
ROAD_MASK_THRESHOLD = 0.25

FOOT_ROAD_THRESHOLD = 0.2

TRACK_HISTORY = 50

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def remove_small_road_regions(road_mask, min_area=500):

    binary = (road_mask > 0).astype(np.uint8)

    num_labels, labels, stats, centroids = \
        cv2.connectedComponentsWithStats(
            binary,
            connectivity=8
        )

    cleaned_mask = np.zeros_like(road_mask)

    if num_labels <= 1:
        return cleaned_mask

    areas = stats[1:, cv2.CC_STAT_AREA]

    largest_label = 1 + np.argmax(areas)

    cleaned_mask[labels == largest_label] = 255

    return cleaned_mask


def enhance_image(image):

    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit= 3.0,
        tileGridSize=(8, 8)
    )

    l = clahe.apply(l)

    enhanced = cv2.merge((l, a, b))

    enhanced = cv2.cvtColor(
        enhanced,
        cv2.COLOR_LAB2RGB
    )


    alpha = 0.7  
    beta = 25   

    enhanced = cv2.convertScaleAbs(
        enhanced,
        alpha=alpha,
        beta=beta
    )

    return enhanced


def load_models():

    print("Device:", DEVICE)

    if DEVICE == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    sam3_model = build_sam3_image_model(
        checkpoint_path=r"...\sam3.pt",
        device=DEVICE
    )

    sam3_model.eval()

    sam3_processor = Sam3Processor(sam3_model)

    print("\nSAM 3 loaded successfully.")

    return sam3_model, sam3_processor


def get_sam3_mask(processor, frame_rgb, CONFIDENCE_THRESHOLD=ROAD_MASK_THRESHOLD):
    CONFIDENCE_THRESHOLD = CONFIDENCE_THRESHOLD
    image = Image.fromarray(
        frame_rgb.astype(np.uint8)
    ).convert("RGB")

    prompts = ["road", "paved road","unpaved road"]

    road_mask = np.zeros(
        frame_rgb.shape[:2],
        dtype=np.uint8
    )

    with torch.inference_mode():

        if DEVICE == "cuda":

            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16
            ):

                state = processor.set_image(image)

                for prompt in prompts:

                    output = processor.set_text_prompt(
                        state=state,
                        prompt=prompt
                    )

                    scores = output["scores"]
                    masks = output["masks"]

                    CONFIDENCE_THRESHOLD = CONFIDENCE_THRESHOLD

                    valid_indices = scores >= CONFIDENCE_THRESHOLD

                    masks = masks[valid_indices]


                    if masks is None or masks.numel() == 0:
                        continue

                    combined_mask = masks.bool().any(dim=0)

                    mask = (
                        combined_mask.squeeze()
                        .float()
                        .cpu()
                        .numpy()
                    )

                    if mask.ndim != 2:
                        continue

                    mask = cv2.resize(
                        mask,
                        (frame_rgb.shape[1], frame_rgb.shape[0]),
                        interpolation=cv2.INTER_NEAREST
                    )

                    road_mask = np.maximum(
                        road_mask,
                        (mask > 0).astype(np.uint8)
                    )

        else:

            state = processor.set_image(image)

            for prompt in prompts:

                output = processor.set_text_prompt(
                    state=state,
                    prompt=prompt
                )

                masks = output.get("masks")

                if masks is None or masks.numel() == 0:
                    continue

                combined_mask = masks.bool().any(dim=0)

                mask = (
                    combined_mask.squeeze()
                    .float()
                    .cpu()
                    .numpy()
                )

                if mask.ndim != 2:
                    continue

                mask = cv2.resize(
                    mask,
                    (frame_rgb.shape[1], frame_rgb.shape[0]),
                    interpolation=cv2.INTER_NEAREST
                )

                road_mask = np.maximum(
                    road_mask,
                    (mask > 0).astype(np.uint8)
                )

    return road_mask

def get_sam3_person_detections(processor, frame_rgb,
                               confidence_threshold=PERSON_CONFIDENCE):    
    image = Image.fromarray(frame_rgb.astype(np.uint8)).convert("RGB")
    detections = []

    with torch.inference_mode():
        if DEVICE == "cuda":
            inference_context = torch.autocast(
                device_type="cuda", dtype=torch.bfloat16
            )
        else:
            from contextlib import nullcontext
            inference_context = nullcontext()

        with inference_context:
            state = processor.set_image(image)

            for prompt in ("person", "pedestrian"):
                output = processor.set_text_prompt(
                    state=state,
                    prompt=prompt
                )

                scores = output.get("scores")
                masks = output.get("masks")

                if masks is None or masks.numel() == 0:
                    continue

                masks = masks.detach()
                if scores is not None:
                    scores = scores.detach().reshape(-1)

                if masks.ndim == 2:
                    masks = masks.unsqueeze(0)
                elif masks.ndim == 4 and masks.shape[1] == 1:
                    masks = masks[:, 0]
                elif masks.ndim == 4 and masks.shape[-1] == 1:
                    masks = masks[..., 0]

                for index in range(masks.shape[0]):
                    confidence = (
                        float(scores[index].float().cpu().item())
                        if scores is not None and index < scores.numel()
                        else 1.0
                    )
                    if confidence < confidence_threshold:
                        continue

                    mask = masks[index].squeeze().float().cpu().numpy()
                    if mask.ndim != 2:
                        continue

                    binary = (mask > 0.0).astype(np.uint8)
                    if binary.shape != frame_rgb.shape[:2]:
                        binary = cv2.resize(
                            binary,
                            (frame_rgb.shape[1], frame_rgb.shape[0]),
                            interpolation=cv2.INTER_NEAREST
                        )

                    if int(binary.sum()) < PERSON_MIN_MASK_AREA:
                        continue

                    ys, xs = np.where(binary > 0)
                    if xs.size == 0 or ys.size == 0:
                        continue

                    x1, y1 = int(xs.min()), int(ys.min())
                    x2, y2 = int(xs.max()) + 1, int(ys.max()) + 1
                    if x2 > x1 and y2 > y1:
                        detections.append((x1, y1, x2, y2, confidence))

    return non_max_suppression(detections, iou_threshold=0.50)


def box_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def non_max_suppression(detections, iou_threshold=0.50):
    """Remove duplicate boxes generated by overlapping text prompts."""
    detections = sorted(detections, key=lambda item: item[4], reverse=True)
    kept = []
    for detection in detections:
        box = detection[:4]
        if all(box_iou(box, existing[:4]) < iou_threshold for existing in kept):
            kept.append(detection)
    return kept


class IoUTracker:
    def __init__(self, iou_threshold=TRACK_IOU_THRESHOLD, max_age=TRACK_MAX_AGE):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.next_id = 1
        self.tracks = {}

    def update(self, detections):
        for track in self.tracks.values():
            track["age"] += 1

        candidates = []
        for track_id, track in self.tracks.items():
            for det_index, detection in enumerate(detections):
                overlap = box_iou(track["box"], detection[:4])
                if overlap >= self.iou_threshold:
                    candidates.append((overlap, track_id, det_index))

        candidates.sort(reverse=True)
        used_tracks, used_detections = set(), set()
        assignments = {}

        for overlap, track_id, det_index in candidates:
            if track_id in used_tracks or det_index in used_detections:
                continue
            used_tracks.add(track_id)
            used_detections.add(det_index)
            assignments[det_index] = track_id

        output = []
        for det_index, detection in enumerate(detections):
            box = tuple(map(int, detection[:4]))
            confidence = float(detection[4])

            if det_index in assignments:
                track_id = assignments[det_index]
            else:
                track_id = self.next_id
                self.next_id += 1

            self.tracks[track_id] = {"box": box, "age": 0}
            output.append((box, track_id, confidence))

        self.tracks = {
            track_id: track
            for track_id, track in self.tracks.items()
            if track["age"] <= self.max_age
        }
        return output

def draw_road_boundaries(frame, road_mask):

    contours, _ = cv2.findContours(
        road_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    contours = [
        contour for contour in contours
        if cv2.contourArea(contour) > 500
    ]

    cv2.drawContours(
        frame,
        contours,
        -1,
        (0, 255, 255),
        2
    )


def check_foot_on_road(road_mask, x, y):

    height, width = road_mask.shape
    radius_x = 1
    radius_y = 1

    x1 = max(0, x - radius_x)
    x2 = min(width, x + radius_x + 1)

    y1 = max(0, y - radius_y)
    y2 = min(height, y + radius_y + 1)

    region = road_mask[y1:y2, x1:x2]

    if region.size == 0:
        return False

    overlap = np.mean(region > 0)

    return overlap >= FOOT_ROAD_THRESHOLD

def estimate_movement(track_history, track_id):

    positions = track_history[track_id]

    if len(positions) < 5:
        return "TRACKING"

    old_x, old_y = positions[0]
    new_x, new_y = positions[-1]

    dx = new_x - old_x
    dy = new_y - old_y

    if abs(dx) < 8 and abs(dy) < 8:
        return "STATIONARY"

    if abs(dx) > abs(dy):
        return "MOVING LEFT" if dx < 0 else "MOVING RIGHT"

    return "MOVING UP" if dy < 0 else "MOVING DOWN"

def get_center_crop(frame):
    h, w = frame.shape[:2]
    if size_offset == True:
        start_x =w // 3 - 300 
        end_x = (2 * w) // 3 + 300
    else:
        start_x = 0
        end_x = w 

    cropped = frame[:, start_x:end_x]

    return cropped, start_x, end_x


def process_video():
    count = 0
    video_path = Path(VIDEO_PATH)

    if not video_path.exists():
        raise FileNotFoundError(
            f"Video not found: {video_path}"
        )

    sam3_model, sam3_processor = load_models()
    pedestrian_tracker = IoUTracker()

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError("Could not open input video.")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not fps or fps <= 0:
        fps = 30.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    output_path = Path(OUTPUT_PATH)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        raise RuntimeError("Could not create output video.")

    frame_number = 0

    road_mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    track_history = defaultdict(
        lambda: deque(maxlen=TRACK_HISTORY)
    )

    print("\nStarting video processing...")
    print("Total frames:", total_frames)

    try:

        while True:
            if count >= total_frames / n:
                break
            count += 1
            ret, frame = cap.read()

            if not ret:
                break

            frame_number += 1

            if (
                frame_number == 1
                or (frame_number - 1) % SAM_EVERY_N_FRAMES == 0
            ):

                cropped_frame, start_x, end_x = get_center_crop(frame)

                frame_rgb = cv2.cvtColor(
                    cropped_frame,
                    cv2.COLOR_BGR2RGB
                )

                frame_rgb = enhance_image(frame_rgb)

                with torch.inference_mode():

                    cropped_road_mask = get_sam3_mask(
                        sam3_processor,
                        frame_rgb, ROAD_MASK_THRESHOLD
                    )

                cropped_road_mask = remove_small_road_regions(
                    cropped_road_mask,
                    min_area=2000
                )

                road_mask = np.zeros(
                    (height, width),
                    dtype=np.uint8
                )

                road_mask[:, start_x:end_x] = cropped_road_mask

            overlay = frame.copy()

            overlay[road_mask > 0] = (
                0.55 * overlay[road_mask > 0]
                + 0.45 * np.array([0, 180, 0])
            ).astype(np.uint8)

            frame = cv2.addWeighted(
                overlay,
                0.55,
                frame,
                0.45,
                0
            )

            draw_road_boundaries(
                frame,
                road_mask
            )

            cropped_frame, start_x, end_x = get_center_crop(frame)
            cropped_rgb = cv2.cvtColor(cropped_frame, cv2.COLOR_BGR2RGB)
            enhanced_rgb = enhance_image(cropped_rgb)

            detections = get_sam3_person_detections(
                sam3_processor,
                enhanced_rgb,
                PERSON_CONFIDENCE
            )
            tracked_people = pedestrian_tracker.update(detections)

            person_count = 0
            crossing_count = 0

            for (box_coords, track_id, confidence) in tracked_people:
                x1, y1, x2, y2 = box_coords

                x1 += start_x
                x2 += start_x

                person_count += 1

                foot_x = (x1 + x2) // 2
                foot_y = y2

                track_history[track_id].append((foot_x, foot_y))
                movement = estimate_movement(track_history, track_id)

                on_road = check_foot_on_road(
                    road_mask, foot_x, foot_y
                )

                if on_road:
                    status = "POSSIBLE ROAD CROSSING"
                    color = (0, 165, 255)
                    crossing_count += 1
                else:
                    status = "NOT ON ROAD"
                    color = (255, 100, 0)

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.circle(frame, (foot_x, foot_y), 5, (0, 0, 255), -1)

                label = f"Person {track_id} {confidence:.2f}"
                cv2.putText(
                    frame, label, (x1, max(20, y1 - 30)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2
                )
                cv2.putText(
                    frame, status, (x1, max(40, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2
                )
                cv2.putText(
                    frame, movement, (x1, min(height - 10, y2 + 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2
                )

            cv2.rectangle(
                frame,
                (10, 10),
                (370, 105),
                (20, 20, 20),
                -1
            )

            cv2.putText(
                frame,
                "SAM 3 Pedestrian Detection",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Frame: {frame_number}/{total_frames}",
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

            cv2.putText(
                frame,
                f"Pedestrians: {person_count} | Possible crossings: {crossing_count}",
                (20, 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 255, 255),
                1
            )

            writer.write(frame)

            cv2.imshow(
                "Pedestrian Crossing Detection",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("Processing stopped by user.")
                break

            if frame_number % 30 == 0:
                print(
                    f"Processed {frame_number}/{total_frames} frames"
                )

    finally:

        cap.release()
        writer.release()
        cv2.destroyAllWindows()

        del sam3_processor
        del sam3_model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print("Output saved to:")
    print(output_path)

if __name__ == "__main__":
    process_video()
