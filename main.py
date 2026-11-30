"""
main.py

AI-Based Adaptive Smart Traffic Signal Management System
 computer-vision prototype.

Pipeline:
    Traffic Video -> Vehicle Detection (YOLOv8) -> Lane-wise Vehicle Count
    -> Traffic Density -> Weighted Traffic Demand -> Adaptive Signal Timing

Run with:
    python main.py

Place exactly one traffic video inside videos/ before running.
"""

import os
import sys
import glob
import json

import cv2
import numpy as np
from ultralytics import YOLO

import config
from tracker import CentroidTracker
import traffic_logic


# ---------------------------------------------------------------------------
# Setup helpers
# ---------------------------------------------------------------------------

def find_video_file():
    """Return the path of the first video file found in config.VIDEO_FOLDER."""
    if not os.path.isdir(config.VIDEO_FOLDER):
        print(f"[ERROR] '{config.VIDEO_FOLDER}/' folder not found.")
        sys.exit(1)

    extensions = ("*.mp4", "*.avi", "*.mov", "*.mkv")
    candidates = []
    for ext in extensions:
        candidates.extend(glob.glob(os.path.join(config.VIDEO_FOLDER, ext)))

    if not candidates:
        print(f"[ERROR] No video file found in '{config.VIDEO_FOLDER}/'. "
              f"Place a traffic video there (e.g. traffic_video.mp4) and re-run.")
        sys.exit(1)

    return sorted(candidates)[0]


def load_lanes():
    """Load lane polygons from lanes.json and scale them if the video's
    resolution differs from the resolution the polygons were defined at."""
    if not os.path.isfile(config.LANES_FILE):
        print(f"[ERROR] '{config.LANES_FILE}' not found.")
        sys.exit(1)

    with open(config.LANES_FILE, "r") as f:
        data = json.load(f)

    lanes = {name: np.array(points, dtype=np.int32) for name, points in data["lanes"].items()}
    defined_w = data.get("frame_width")
    defined_h = data.get("frame_height")
    return lanes, defined_w, defined_h


def scale_lanes(lanes, defined_w, defined_h, actual_w, actual_h):
    """If lanes.json was authored for a different resolution than the actual
    processed frame, scale every polygon point so it still lines up."""
    if not defined_w or not defined_h:
        return lanes
    if defined_w == actual_w and defined_h == actual_h:
        return lanes

    scale_x = actual_w / defined_w
    scale_y = actual_h / defined_h

    scaled = {}
    for name, polygon in lanes.items():
        scaled_polygon = polygon.astype(np.float64)
        scaled_polygon[:, 0] *= scale_x
        scaled_polygon[:, 1] *= scale_y
        scaled[name] = scaled_polygon.astype(np.int32)
    return scaled


def point_in_lane(point, lanes):
    """Return the name of the lane whose polygon contains `point`, or None."""
    for name, polygon in lanes.items():
        if cv2.pointPolygonTest(polygon, point, False) >= 0:
            return name
    return None


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

def draw_lane_boundaries(frame, lanes):
    colors = [(255, 180, 0), (0, 200, 255), (0, 255, 120), (200, 100, 255)]
    for i, (name, polygon) in enumerate(lanes.items()):
        color = colors[i % len(colors)]
        cv2.polylines(frame, [polygon], isClosed=True, color=color, thickness=2)
        label_pos = tuple(polygon[0])
        cv2.putText(frame, name, label_pos, cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, color, 2, cv2.LINE_AA)


def draw_detections(frame, boxes):
    for (x1, y1, x2, y2, label, conf) in boxes:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        text = f"{label} {conf:.2f}"
        cv2.putText(frame, text, (x1, max(y1 - 6, 0)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 255, 0), 1, cv2.LINE_AA)


def draw_results_panel(frame, lane_counts, lane_class_counts, densities, demands, green_times, priority_lane):
    """Draw the semi-transparent results panel in the top-left corner."""
    lines = ["TRAFFIC ANALYSIS", ""]
    for lane in lane_counts:
        count = lane_counts[lane]
        density = densities[lane]
        demand = demands[lane]
        green = green_times[lane]
        lines.append(f"{lane}: {count:2d} vehicles | Density: {density:<6s} | Demand: {demand:3d} | Green: {green:2d}s")
    lines.append("")
    lines.append(f"Current Priority: {priority_lane}")

    panel_w = 560
    panel_h = 24 * len(lines) + 20
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, config.OVERLAY_ALPHA, frame, 1 - config.OVERLAY_ALPHA, 0, frame)

    y = 34
    for i, line in enumerate(lines):
        color = (0, 255, 255) if line.startswith("TRAFFIC") else \
                (0, 165, 255) if line.startswith("Current Priority") else (255, 255, 255)
        weight = 2 if (line.startswith("TRAFFIC") or line.startswith("Current Priority")) else 1
        cv2.putText(frame, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX,
                    config.OVERLAY_FONT_SCALE, color, weight, cv2.LINE_AA)
        y += 24


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main():
    video_path = find_video_file()
    print(f"[INFO] Using video: {video_path}")

    print(f"[INFO] Loading YOLO model from '{config.MODEL_PATH}' "
          f"(will download automatically if not present)...")
    model = YOLO(config.MODEL_PATH)

    lanes_raw, defined_w, defined_h = load_lanes()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video: {video_path}")
        sys.exit(1)

    tracker = CentroidTracker(
        max_disappeared=config.TRACKER_MAX_DISAPPEARED,
        max_distance=config.TRACKER_MAX_DISTANCE,
    )

    # Permanent per-lane counters. These only ever go up, once per unique
    # tracked vehicle, so the same car isn't re-counted every frame.
    lane_counts = {name: 0 for name in lanes_raw}
    lane_class_counts = {name: {v: 0 for v in config.VEHICLE_WEIGHTS} for name in lanes_raw}

    lanes = None  # will be set (and scaled) once we know the actual frame size

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        if config.PROCESS_WIDTH is not None:
            h, w = frame.shape[:2]
            scale = config.PROCESS_WIDTH / w
            frame = cv2.resize(frame, (config.PROCESS_WIDTH, int(h * scale)))

        if lanes is None:
            fh, fw = frame.shape[:2]
            lanes = scale_lanes(lanes_raw, defined_w, defined_h, fw, fh)

        # ---- Detection ----
        results = model(frame, verbose=False, conf=config.CONFIDENCE_THRESHOLD)[0]

        detections = []  # (centroid, label) for the tracker
        draw_boxes = []  # (x1,y1,x2,y2,label,conf) for drawing

        for box in results.boxes:
            cls_id = int(box.cls[0])
            if cls_id not in config.VEHICLE_CLASSES:
                continue
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label = config.VEHICLE_CLASSES[cls_id]

            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            detections.append(((cx, cy), label))
            draw_boxes.append((x1, y1, x2, y2, label, conf))

        # ---- Tracking (avoids counting the same vehicle every frame) ----
        visible_objects = tracker.update(detections)

        # ---- Lane assignment + one-time counting per tracked vehicle ----
        for object_id, (centroid, label) in visible_objects.items():
            lane_name = point_in_lane((float(centroid[0]), float(centroid[1])), lanes)
            if lane_name is None:
                continue
            if not tracker.already_counted(object_id):
                lane_counts[lane_name] += 1
                lane_class_counts[lane_name][label] = lane_class_counts[lane_name].get(label, 0) + 1
                tracker.mark_counted(object_id, lane_name)

        # ---- Traffic logic ----
        densities = {lane: traffic_logic.get_density(count) for lane, count in lane_counts.items()}
        demands = {lane: traffic_logic.get_weighted_demand(lane_class_counts[lane]) for lane in lane_counts}
        green_times = traffic_logic.get_adaptive_green_times(demands)
        priority_lane = traffic_logic.get_priority_lane(demands)

        # ---- Drawing ----
        if config.SHOW_LANE_BOUNDARIES:
            draw_lane_boundaries(frame, lanes)
        draw_detections(frame, draw_boxes)
        draw_results_panel(frame, lane_counts, lane_class_counts, densities, demands, green_times, priority_lane)

        cv2.imshow(config.WINDOW_NAME, frame)

        # Press 'q' to quit early.
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    print("\n[INFO] Final lane-wise summary:")
    for lane in lane_counts:
        print(f"  {lane}: {lane_counts[lane]} vehicles | "
              f"Density: {densities[lane]} | Demand: {demands[lane]} | "
              f"Green: {green_times[lane]}s")
    print(f"  Current Priority: {priority_lane}")


if __name__ == "__main__":
    main()
