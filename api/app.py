import io
import base64
import numpy as np
import cv2
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pipeline import VisionPipeline


app = FastAPI(
    title="Vision Caption API",
    description="Upload an image, get back object detections and a scene caption.",
    version="1.0.0"
)

# load once at startup
pipeline = None

@app.on_event("startup")
def load_model():
    global pipeline
    pipeline = VisionPipeline()


@app.get("/")
def root():
    return {"message": "Vision Caption API is running. POST an image to /predict"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Upload an image file.
    Returns:
    - scene_caption: natural language description of the scene
    - detections: list of detected objects with confidence scores
    - annotated_image: base64 encoded annotated image
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Only image files are accepted.")

    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if frame is None:
        raise HTTPException(status_code=400, detail="Could not decode image.")

    annotated, caption = pipeline.process_frame(frame)

    # get detections as list
    results = pipeline.detect(frame)
    detections = []
    for box in results.boxes:
        if float(box.conf[0]) < 0.4:
            continue
        detections.append({
            "label": pipeline.detector.names[int(box.cls[0])],
            "confidence": round(float(box.conf[0]), 3),
            "bbox": list(map(int, box.xyxy[0].tolist()))
        })

    # encode annotated image to base64
    _, buffer = cv2.imencode(".jpg", annotated)
    img_b64 = base64.b64encode(buffer).decode("utf-8")

    return JSONResponse({
        "scene_caption": caption,
        "detections": detections,
        "annotated_image": img_b64
    })


@app.post("/caption")
async def caption_only(file: UploadFile = File(...)):
    """Just returns the scene caption, no detection."""
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    caption = pipeline.caption(image)
    return {"caption": caption}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
