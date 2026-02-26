import cv2
import torch
import numpy as np
from PIL import Image
from ultralytics import YOLO
from transformers import BlipProcessor, BlipForConditionalGeneration


class VisionPipeline:
    def __init__(self, yolo_model="yolov8n.pt", device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[INFO] Loading models on {self.device}...")

        # load yolo
        self.detector = YOLO(yolo_model)

        # load blip (using blip-base, lighter than blip-2 for most setups)
        self.processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        self.captioner = BlipForConditionalGeneration.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        ).to(self.device)

        print("[INFO] Models ready.")

    def detect(self, frame):
        """Run yolo on a frame, return results."""
        results = self.detector(frame, verbose=False)
        return results[0]

    def caption(self, image: Image.Image, prompt="a photo of"):
        """Generate a caption for a given PIL image."""
        inputs = self.processor(image, prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            output = self.captioner.generate(**inputs, max_new_tokens=40)
        return self.processor.decode(output[0], skip_special_tokens=True)

    def process_frame(self, frame):
        """
        Full pipeline on a single frame:
        - detect objects
        - caption the whole scene
        - annotate frame with boxes + labels
        returns annotated frame and scene caption
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        # scene level caption
        scene_caption = self.caption(pil_img)

        # object detection
        results = self.detect(frame)
        boxes = results.boxes

        annotated = frame.copy()

        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            label = self.detector.names[cls_id]

            if conf < 0.4:
                continue

            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 200, 0), 2)
            text = f"{label} {conf:.2f}"
            cv2.putText(annotated, text, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 0), 2)

        # overlay scene caption at bottom
        h, w = annotated.shape[:2]
        overlay = annotated.copy()
        cv2.rectangle(overlay, (0, h - 40), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, annotated, 0.5, 0, annotated)
        cv2.putText(annotated, scene_caption, (10, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        return annotated, scene_caption

    def run_webcam(self):
        """Live webcam demo. Press Q to quit."""
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("[ERROR] Could not open webcam.")
            return

        print("[INFO] Webcam started. Press Q to quit.")
        frame_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # caption every 15 frames to keep it smooth
            if frame_count % 15 == 0:
                annotated, caption = self.process_frame(frame)
                self._last_frame = annotated
                print(f"[CAPTION] {caption}")
            else:
                annotated = self._last_frame if hasattr(self, "_last_frame") else frame

            cv2.imshow("Vision Pipeline", annotated)
            frame_count += 1

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()

    def run_on_image(self, image_path: str):
        """Run pipeline on a single image file."""
        frame = cv2.imread(image_path)
        if frame is None:
            raise FileNotFoundError(f"Image not found: {image_path}")
        annotated, caption = self.process_frame(frame)
        out_path = image_path.replace(".", "_output.")
        cv2.imwrite(out_path, annotated)
        print(f"[CAPTION] {caption}")
        print(f"[SAVED]   {out_path}")
        return annotated, caption


if __name__ == "__main__":
    pipeline = VisionPipeline()
    pipeline.run_webcam()
