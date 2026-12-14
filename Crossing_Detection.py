
import os
import glob
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from ultralytics import YOLO




IMAGE_FOLDER = "/content/videos/6" #change path to your folder with frames
YOLO_MODEL = "yolov8n.pt"

ROAD_PROMPT = "unpaved or paved road" # other options for prompt: "road", "drivable road surface"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CONFIDENCE_THRESHOLD = 0.25
MIN_ROAD_AREA = 500


# 1. CHECK SAM 3

def check_sam3():

    if "sam3_model" not in globals() or "sam3_processor" not in globals():
        raise RuntimeError(
            "SAM 3 is not loaded. Run your SAM 3 loading cell first."
        )

    print("SAM 3 ready!")
    print("Using device:", DEVICE)


# 2. REMOVE SMALL ROAD REGIONS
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

    for label in range(1, num_labels):

        area = stats[label, cv2.CC_STAT_AREA]

        if area >= min_area:
            cleaned_mask[labels == label] = 255

    return cleaned_mask


# 3. SAM 3 ROAD SEGMENTATION
def segment_road_sam3(image_rgb):

    pil_img = Image.fromarray(
        image_rgb.astype(np.uint8)
    ).convert("RGB")

    with torch.inference_mode():

        if DEVICE == "cuda":

            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16
            ):

                inference_state = sam3_processor.set_image(
                    pil_img
                )

                output = sam3_processor.set_text_prompt(
                    state=inference_state,
                    prompt=ROAD_PROMPT
                )

        else:

            inference_state = sam3_processor.set_image(
                pil_img
            )

            output = sam3_processor.set_text_prompt(
                state=inference_state,
                prompt=ROAD_PROMPT
            )

    masks = output["masks"]

    road_mask = np.zeros(
        image_rgb.shape[:2],
        dtype=np.uint8
    )

    if masks is None or masks.numel() == 0:
        return road_mask

    combined_mask = masks.bool().any(dim=0)

    road_mask = (
        combined_mask.squeeze()
        .cpu()
        .numpy()
        .astype(np.uint8) * 255
    )

    kernel = np.ones((5, 5), np.uint8)

    road_mask = cv2.morphologyEx(
        road_mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    road_mask = cv2.morphologyEx(
        road_mask,
        cv2.MORPH_OPEN,
        kernel
    )

    return road_mask


# 4. IMAGE ENHANCEMENT
def enhance_image(image):

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2HSV
    )

    hsv[:, :, 1] = cv2.equalizeHist(
        hsv[:, :, 1]
    )

    enhanced = cv2.cvtColor(
        hsv,
        cv2.COLOR_HSV2RGB
    )

    lab = cv2.cvtColor(
        enhanced,
        cv2.COLOR_RGB2LAB
    )

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    l = clahe.apply(l)

    lab = cv2.merge((l, a, b))

    enhanced = cv2.cvtColor(
        lab,
        cv2.COLOR_LAB2RGB
    )

    return enhanced


# 5. ROAD BOUNDARIES AND VANISHING POINT
def extract_road_lines(frame_road_mask, annotated):

    h, w = frame_road_mask.shape

    left_points = []
    right_points = []

    for y in range(int(h * 0.30), h, 5):

        row = frame_road_mask[y, :]

        road_pixels = np.where(row > 0)[0]

        if len(road_pixels) > 10:

            left_x = road_pixels[0]
            right_x = road_pixels[-1]

            left_points.append((left_x, y))
            right_points.append((right_x, y))

            cv2.circle(
                annotated,
                (left_x, y),
                2,
                (0, 255, 0),
                -1
            )

            cv2.circle(
                annotated,
                (right_x, y),
                2,
                (0, 0, 255),
                -1
            )

    def fit_line(points):

        if len(points) < 2:
            return None

        pts = np.array(points)

        ys = pts[:, 1]
        xs = pts[:, 0]

        a, b = np.polyfit(ys, xs, 1)

        return a, b

    left_line = fit_line(left_points)
    right_line = fit_line(right_points)

    vanishing_point = None

    if left_line is not None and right_line is not None:

        a1, b1 = left_line
        a2, b2 = right_line

        if abs(a1 - a2) > 1e-6:

            y_vp = (b2 - b1) / (a1 - a2)
            x_vp = a1 * y_vp + b1

            vanishing_point = (
                int(x_vp),
                int(y_vp)
            )

        for line, color in [
            (left_line, (0, 255, 0)),
            (right_line, (0, 0, 255))
        ]:

            a, b = line

            y1 = int(h * 0.30)
            y2 = h - 1

            x1 = int(a * y1 + b)
            x2 = int(a * y2 + b)

            cv2.line(
                annotated,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

    if vanishing_point is not None:

        vx, vy = vanishing_point

        if 0 <= vx < w and 0 <= vy < h:

            cv2.circle(
                annotated,
                vanishing_point,
                7,
                (255, 255, 0),
                -1
            )

    return annotated, vanishing_point


# 6. YOLO PEDESTRIAN DETECTION
def detect_pedestrians(cropped, frame_road_mask, annotated, yolo_model):

    yolo_results = yolo_model(
        cropped,
        conf=CONFIDENCE_THRESHOLD,
        verbose=False
    )

    pedestrian_detected = False
    crossing_detected = False

    for result in yolo_results:

        for box in result.boxes:

            class_id = int(box.cls[0])

            # COCO class 0 = person
            if class_id != 0:
                continue

            pedestrian_detected = True

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0].tolist()
            )

            foot_x = (x1 + x2) // 2

            foot_y = min(
                frame_road_mask.shape[0] - 1,
                y2
            )

            # here you can change radius for larger or smaller area around the foot point
            radius = 8

            y_min = max(0, foot_y - radius)
            y_max = min(
                frame_road_mask.shape[0],
                foot_y + radius + 1
            )

            x_min = max(0, foot_x - radius)
            x_max = min(
                frame_road_mask.shape[1],
                foot_x + radius + 1
            )

            region = frame_road_mask[
                y_min:y_max,
                x_min:x_max
            ]

            road_ratio = (
                np.count_nonzero(region) / region.size
                if region.size > 0 else 0
            )

            if road_ratio > 0.4:

                crossing_detected = True

                color = (255, 0, 0)
                label = "Person on road"

                print("Person on road detected!")

            else:

                color = (255, 255, 0)
                label = "Person"

            cv2.rectangle(
                annotated,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            cv2.circle(
                annotated,
                (foot_x, foot_y),
                5,
                (255, 0, 255),
                -1
            )

            cv2.putText(
                annotated,
                label,
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

    return annotated, pedestrian_detected, crossing_detected


# 7. PROCESS ALL FRAMES
def process_frames(all_img_paths, yolo_model):

    crossing_frames = []
    results_summary = []

    for frame_index, img_path in enumerate(all_img_paths):

        print(
            f"\rProcessing frame {frame_index + 1}/{len(all_img_paths)}",
            end=""
        )

        frame = cv2.imread(img_path)

        if frame is None:
            continue

        frame_rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        h, w, _ = frame_rgb.shape

        # our frame size were too large, we used this to focus on main part of the frame, you can adjust these values or remove them for your project
        start_x = max(0, w // 3 - 300)
        end_x = min(w, 2 * (w // 3) + 300)

        if end_x <= start_x:
            continue

        cropped = frame_rgb[:, start_x:end_x]

        cropped_enhanced = enhance_image(cropped)

        frame_road_mask = segment_road_sam3(
            cropped_enhanced
        )

        frame_road_mask = remove_small_road_regions(
            frame_road_mask,
            min_area=MIN_ROAD_AREA
        )

        annotated = cropped.copy()

        annotated, vanishing_point = extract_road_lines(
            frame_road_mask,
            annotated
        )

        annotated, pedestrian_detected, crossing_detected = \
            detect_pedestrians(
                cropped,
                frame_road_mask,
                annotated,
                yolo_model
            )

        if crossing_detected:

            crossing_frames.append(
                (
                    img_path,
                    annotated.copy(),
                    frame_road_mask.copy()
                )
            )

        results_summary.append({
            "frame": os.path.basename(img_path),
            "pedestrian_detected": pedestrian_detected,
            "crossing_detected": crossing_detected,
            "vanishing_point": vanishing_point
        })

    print("\nProcessing completed!")

    return crossing_frames, results_summary


# 8. DISPLAY RESULTS
def display_results(results_summary, crossing_frames):
    print(
        "Total frames:",
        len(results_summary)
    )

    print(
        "Frames with detected pedestrians:",
        sum(x["pedestrian_detected"] for x in results_summary)
    )

    print(
        "Frames with possible road crossings:",
        sum(x["crossing_detected"] for x in results_summary)
    )

    if crossing_frames:

        first_path, first_annotated, first_mask = crossing_frames[0]

        print("First possible crossing:", first_path)

        plt.figure(figsize=(15, 6))

        plt.subplot(1, 2, 1)

        plt.imshow(first_annotated)

        plt.title("Pedestrian / Possible Road Crossing")

        plt.axis("off")

        plt.subplot(1, 2, 2)

        plt.imshow(first_mask, cmap="gray")

        plt.title("SAM 3 Road Mask")

        plt.axis("off")

        plt.show()

    else:

        print("No possible road crossings detected.")


# 9. MAIN FUNCTION
def main():

    check_sam3()

    print("Loading YOLOv8...")

    yolo_model = YOLO(YOLO_MODEL)

    print("YOLO loaded successfully!")

    all_img_paths = sorted(
        glob.glob(
            os.path.join(IMAGE_FOLDER, "img_*.jpg")
        )
    )

    print(
        f"Found {len(all_img_paths)} images to process."
    )

    if len(all_img_paths) == 0:

        raise RuntimeError(
            "No images found in the input folder."
        )

    crossing_frames, results_summary = process_frames(
        all_img_paths,
        yolo_model
    )

    display_results(
        results_summary,
        crossing_frames
    )

# 10. EXECUTION
if __name__ == "__main__":

    main()
