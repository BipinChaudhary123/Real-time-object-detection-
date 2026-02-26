import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import gradio as gr
from PIL import Image
from pipeline import VisionPipeline

pipeline = VisionPipeline()


def run_pipeline(image: Image.Image):
    """Takes a PIL image from Gradio and returns annotated image + caption + detections."""
    if image is None:
        return None, "No image provided.", ""

    frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    annotated, caption = pipeline.process_frame(frame)
    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    pil_out = Image.fromarray(annotated_rgb)

    # build detection summary
    results = pipeline.detect(frame)
    detection_lines = []
    for box in results.boxes:
        conf = float(box.conf[0])
        if conf < 0.4:
            continue
        label = pipeline.detector.names[int(box.cls[0])]
        detection_lines.append(f"• {label}  ({conf:.0%} confidence)")

    detection_text = "\n".join(detection_lines) if detection_lines else "No objects detected."

    return pil_out, caption, detection_text


with gr.Blocks(title="Real-Time Object Detection & Scene Captioning") as demo:
    gr.Markdown("## Real-Time Object Detection & Scene Captioning")
    gr.Markdown("Upload an image to detect objects and generate a natural language scene description.")

    with gr.Row():
        with gr.Column():
            input_image = gr.Image(type="pil", label="Input Image")
            run_btn = gr.Button("Analyse", variant="primary")

        with gr.Column():
            output_image = gr.Image(type="pil", label="Annotated Output")
            caption_box = gr.Textbox(label="Scene Caption", lines=2)
            detections_box = gr.Textbox(label="Detected Objects", lines=6)

    run_btn.click(
        fn=run_pipeline,
        inputs=[input_image],
        outputs=[output_image, caption_box, detections_box]
    )

    gr.Examples(
        examples=[["assets/sample1.jpg"], ["assets/sample2.jpg"]],
        inputs=[input_image],
        label="Try a sample"
    )


if __name__ == "__main__":
    demo.launch(share=False)
