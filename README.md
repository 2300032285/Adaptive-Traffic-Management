# AI-Based Adaptive Smart Traffic Signal Management System — Review II

Computer-vision prototype. This is **only the Review-II implementation**:
vehicle detection + lane-wise counting + density + weighted demand +
simulated adaptive green-signal timing. It does not include emergency
vehicle priority, V2I, SUMO, RL, hardware, or a web dashboard — those are
later-stage work.

## Pipeline

```
Traffic Video -> Vehicle Detection (YOLOv8) -> Lane-wise Vehicle Count
-> Traffic Density -> Weighted Traffic Demand -> Adaptive Signal Timing
```

## Project Structure

```
smart-traffic/
│
├── main.py           # entry point — run this
├── config.py          # every tunable value (thresholds, weights, timings)
├── tracker.py         # simple centroid tracker (stops double-counting)
├── traffic_logic.py   # density / weighted demand / green-time formulas
├── lanes.json          # 4 lane polygons (edit to match your video)
├── videos/
│   └── (put your traffic_video.mp4 here)
├── models/
│   └── yolov8n.pt      # auto-downloaded on first run if not present
├── requirements.txt
└── README.md
```

## Setup

1. Create a virtual environment (recommended) and install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Place one traffic video in `videos/` (e.g. `videos/traffic_video.mp4`).
   Supported formats: `.mp4`, `.avi`, `.mov`, `.mkv`.

3. (Optional but recommended) Open `lanes.json` and adjust the four lane
   polygons so they roughly match the lanes visible in your video. The
   default is a simple 4-quadrant split of the frame — it will run without
   editing, but real lane boundaries will give more meaningful counts.

## Run

```bash
python main.py
```

- The first run will auto-download `yolov8n.pt` (the lightweight YOLOv8
  model) into `models/` if it isn't already there.
- A window opens showing the video with bounding boxes, lane boundaries,
  and the live traffic-analysis panel in the top-left corner.
- Press `q` in the video window to stop early. A final summary is also
  printed to the terminal when the video ends.

## How the numbers are calculated

- **Detection**: YOLOv8n detects `car`, `motorcycle`, `bus`, `truck` in
  every frame (`CONFIDENCE_THRESHOLD` in `config.py`).
- **Tracking**: a simple centroid tracker (`tracker.py`) assigns a stable
  ID to each vehicle across frames so it is counted exactly once, not once
  per frame.
- **Lane assignment**: each vehicle's bounding-box center is tested against
  the four polygons in `lanes.json` (`cv2.pointPolygonTest`).
- **Density**: lane vehicle count is mapped to LOW / MEDIUM / HIGH using
  the thresholds in `config.py`.
- **Weighted demand**: `Σ(vehicle count × vehicle weight)` per lane, with
  weights `motorcycle=1, car=2, bus=3, truck=3`.
- **Green time**: each lane's demand is compared to the average demand
  across all lanes and scaled into the
  `[MIN_GREEN_TIME, MAX_GREEN_TIME]` range (10–60s by default). This is a
  **software simulation only** — no hardware or physical signals are
  controlled.

## Tuning

Everything that's likely to need adjusting lives in `config.py`:
confidence threshold, density thresholds, vehicle weights, min/max green
time, tracker sensitivity, and display options.
