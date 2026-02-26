# Real-Time Object Detection & Scene Captioning

A computer vision project that combines **YOLOv8** for object detection with **BLIP** (a Vision Language Model) to detect objects in images or live video and describe what's happening in plain English.

Built this as part of my B.Tech (AI/ML) coursework — wanted to go beyond just running a detector and actually have the model *explain* what it sees, which is where BLIP comes in.

---

## What it does

- Detects objects in an image or webcam feed using YOLOv8
- Draws bounding boxes with labels and confidence scores
- Passes the full frame to BLIP to generate a natural language scene caption
- Exposes everything as a REST API (FastAPI) and also has a simple Gradio UI to try it out

---

## Demo

| Input | Output |
|-------|--------|
| Street photo | *"a busy street with cars and people walking on the sidewalk"* |
| Room photo | *"a living room with a couch and a television on the wall"* |

---

## Project Structure

```
vision-caption-system/
├── pipeline.py          # core detection + captioning logic
├── api/
│   └── app.py           # FastAPI endpoints
├── demo/
│   └── gradio_app.py    # Gradio UI
├── assets/              # sample images
├── requirements.txt
└── Dockerfile
```

---

## Setup

**1. Clone the repo**
```bash
git clone https://github.com/BipinChaudhary123/Real-time-object-detection-.git
cd Real-time-object-detection-
```

**2. Create a virtual environment (recommended)**
```bash
python -m venv venv
source venv/bin/activate      # on Windows: venv\Scripts\activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

> First run will automatically download YOLOv8 weights (~6MB) and the BLIP model (~1GB) from Hugging Face. Make sure you have a decent internet connection.

---

## Usage

### Run on webcam
```bash
python pipeline.py
```
Press `Q` to quit.

### Run on a single image
```python
from pipeline import VisionPipeline

pipeline = VisionPipeline()
pipeline.run_on_image("path/to/your/image.jpg")
```

### Start the API
```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
```

Then open `http://localhost:8000/docs` for the interactive Swagger UI.

**Example API call:**
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "accept: application/json" \
  -F "file=@your_image.jpg"
```

**Response:**
```json
{
  "scene_caption": "a person sitting at a desk with a laptop",
  "detections": [
    {"label": "person", "confidence": 0.91, "bbox": [120, 45, 380, 620]},
    {"label": "laptop", "confidence": 0.87, "bbox": [200, 310, 420, 480]}
  ],
  "annotated_image": "<base64_string>"
}
```

### Launch Gradio UI
```bash
python demo/gradio_app.py
```
Opens at `http://localhost:7860`

---

## Run with Docker

```bash
docker build -t vision-caption .
docker run -p 8000:8000 vision-caption
```

---

## Tech Stack

| Component | Library |
|-----------|---------|
| Object Detection | Ultralytics YOLOv8 |
| Scene Captioning | Salesforce BLIP (HuggingFace) |
| Video / Image | OpenCV |
| API | FastAPI + Uvicorn |
| Demo UI | Gradio |
| Containerization | Docker |

---

## Requirements

- Python 3.9+
- 4GB+ RAM (8GB recommended if running on CPU)
- GPU optional but speeds things up a lot — tested on NVIDIA GTX 1650

---

## Known Limitations

- BLIP captioning runs on the full frame, not per-object (per-object captioning is slow without a good GPU)
- Webcam captioning is throttled to every 15 frames to avoid lag
- Model download on first run takes a few minutes

---

## Future Ideas

- Swap BLIP for LLaVA for richer, more detailed descriptions
- Add object tracking across frames
- Bengali/Hindi language caption support

---

## Author

**Bipin Chaudhary**  
B.Tech – AI & ML (Computer Vision)  
Roll No: 11222704
