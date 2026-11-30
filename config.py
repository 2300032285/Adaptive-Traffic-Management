"""
config.py

Single place for every tunable value used by the traffic prototype.
Change numbers here instead of hunting through main.py.
"""

# ---------------------------------------------------------------------------
# Input / model
# ---------------------------------------------------------------------------
VIDEO_FOLDER = "videos"          # program picks the first video file found here
MODEL_PATH = "models/yolov8n.pt" # lightweight YOLO model (auto-downloaded if missing)
LANES_FILE = "lanes.json"

# YOLO confidence threshold (0.0 - 1.0). Lower = more detections, more false positives.
CONFIDENCE_THRESHOLD = 0.35

# COCO class ids we care about (yolov8n.pt is trained on COCO):
# 2 = car, 3 = motorcycle, 5 = bus, 7 = truck
VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# ---------------------------------------------------------------------------
# Vehicle-type weights for the weighted traffic-demand formula
# ---------------------------------------------------------------------------
VEHICLE_WEIGHTS = {
    "motorcycle": 1,
    "car": 2,
    "bus": 3,
    "truck": 3,
}

# ---------------------------------------------------------------------------
# Traffic density thresholds (vehicle count -> density label)
# A lane's count < LOW_MAX  -> LOW
# LOW_MAX <= count < MEDIUM_MAX -> MEDIUM
# count >= MEDIUM_MAX -> HIGH
# ---------------------------------------------------------------------------
DENSITY_LOW_MAX = 5      # below this = LOW
DENSITY_MEDIUM_MAX = 12  # below this (and >= LOW_MAX) = MEDIUM, else HIGH

# ---------------------------------------------------------------------------
# Adaptive signal timing
# ---------------------------------------------------------------------------
MIN_GREEN_TIME = 10   # seconds
MAX_GREEN_TIME = 60   # seconds

# ---------------------------------------------------------------------------
# Simple centroid tracker (used to avoid re-counting the same vehicle
# across consecutive frames)
# ---------------------------------------------------------------------------
TRACKER_MAX_DISAPPEARED = 15   # frames a track can be missing before it's dropped
TRACKER_MAX_DISTANCE = 60      # max pixel distance to match a detection to a track

# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------
SHOW_LANE_BOUNDARIES = True
OVERLAY_FONT_SCALE = 0.55
OVERLAY_ALPHA = 0.55   # transparency of the results panel background
WINDOW_NAME = "Adaptive Smart Traffic Signal - Review II Prototype"

# Resize every frame to this width before processing (keeps things fast on CPU).
# Set to None to keep the original resolution.
PROCESS_WIDTH = 960
