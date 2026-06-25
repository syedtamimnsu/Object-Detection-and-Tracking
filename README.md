# 🎯 Real-Time Object Detection & Tracking

> CodeAlpha AI Internship — Task 4  
> **Author:** Syed Tamim

---

## 📌 Project Description

A real-time computer vision pipeline that detects and tracks multiple objects in live webcam footage or pre-recorded video files.

**Detection** is handled by **YOLOv8** (You Only Look Once v8) — a state-of-the-art single-stage detector that identifies objects and their bounding boxes in each video frame.

**Tracking** is handled by **DeepSORT** (Deep Simple Online and Realtime Tracking) — an algorithm that assigns each detected object a unique, persistent ID across frames using both motion prediction (Kalman Filter) and visual appearance features (deep re-identification embeddings).

### What you see on screen

| Overlay element | Meaning |
|---|---|
| Coloured bounding box | One unique colour per object class/ID |
| `#<ID>  <class>` label | Unique track ID + detected object class (e.g. `#3  person`) |
| `FPS: xx.x` (top-left, green) | Live frame rate |
| `Tracks: N` (bottom-left, cyan) | Number of objects actively tracked |

---

## 🛠️ Installation

> **Python 3.9 or later is required.**

### 1. Clone the repository

```bash
git clone https://github.com/syedtamimnsu/Object-Detection-and-Tracking.git
cd CodeAlpha_ObjectDetection
```

### 2. (Recommended) Create a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

YOLOv8 model weights (`yolov8n.pt`) are downloaded automatically on first run (~6 MB).

---

## ▶️ How to Run

### Webcam mode (default)

```bash
python main.py
```

### Video file mode

```bash
python main.py --source path/to/video.mp4
```

### All available options

```
usage: main.py [-h] [--source SOURCE] [--model MODEL] [--conf CONF] [--max-age MAX_AGE]

optional arguments:
  --source     Video source: 0 for webcam (default) or path to a video file
  --model      YOLOv8 weights: yolov8n/s/m/l/x.pt  (default: yolov8n.pt)
  --conf       Detection confidence threshold 0–1   (default: 0.4)
  --max-age    Frames before a lost track is dropped (default: 30)
```

### Examples

```bash
# Use a higher-accuracy model with stricter confidence
python main.py --model yolov8s.pt --conf 0.5

# Process a specific video file
python main.py --source videos/street.mp4

# Use camera index 1 (second webcam)
python main.py --source 1
```

Press **`Q`** at any time to quit.

---

## 📁 Project Structure

```
CodeAlpha_ObjectDetection/
├── main.py          # Entry point — argument parsing and main frame loop
├── detector.py      # YOLOv8 detection wrapper (ObjectDetector class)
├── tracker.py       # DeepSORT tracking wrapper (ObjectTracker class)
├── utils.py         # Drawing helpers, FPS counter, video source opener
├── requirements.txt # Python dependencies with pinned versions
└── README.md        # This file
```

---

## 🖥️ Sample Output Description

Running on a street-scene video (`--source street.mp4`):

- Multiple **person** tracks with IDs `#1`, `#2`, `#3`, … appear as people walk through the frame
- A **car** at the side of the road gets ID `#7` and retains it as the camera pans
- If a person walks behind a bus and re-emerges, DeepSORT re-assigns the same ID rather than creating a new one
- Live FPS typically ranges from **25–60 FPS** on a modern CPU with the `yolov8n` model, and **60+ FPS** with GPU acceleration

---

## 📦 Libraries Used

| Library | Version | Purpose |
|---|---|---|
| `ultralytics` | 8.2.60 | YOLOv8 object detection model |
| `deep-sort-realtime` | 1.3.2 | DeepSORT multi-object tracker |
| `opencv-python` | 4.10.0.84 | Video capture, frame drawing, display window |
| `numpy` | 1.26.4 | Array operations used throughout |

---

## ⚙️ How It Works (Pipeline Overview)

```
Frame from webcam/file
        │
        ▼
  ┌─────────────┐
  │  YOLOv8     │  → list of ([x1,y1,x2,y2], confidence, class_name)
  │  Detection  │
  └─────────────┘
        │
        ▼
  ┌─────────────┐
  │  DeepSORT   │  → list of confirmed Track objects with stable IDs
  │  Tracking   │
  └─────────────┘
        │
        ▼
  ┌─────────────┐
  │  Annotate   │  → draw coloured boxes, labels (#ID class), FPS
  │  & Display  │
  └─────────────┘
        │
        ▼
    cv2.imshow()
```

---

## 🔧 Troubleshooting

| Problem | Solution |
|---|---|
| `Could not open webcam` | Check camera is connected; try `--source 1` for a second camera |
| Very low FPS | Use `yolov8n.pt` (fastest) or reduce resolution of input video |
| `ImportError` on any library | Re-run `pip install -r requirements.txt` inside your virtual environment |
| Model weights not downloading | Check internet connection; weights are auto-downloaded from Ultralytics |

---

## 📄 License

This project was created as part of the **CodeAlpha AI Internship Program**.  
Free to use for educational purposes.
