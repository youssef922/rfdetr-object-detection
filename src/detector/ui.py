"""Gradio web demo: drop an image, get the boxes."""

from __future__ import annotations

from pathlib import Path

import gradio as gr
from PIL import Image

from .draw import annotate
from .model import Detector

MODE_TEXT = {
    "local": "Fine-tuned weights (4 classes: clothing, book, furniture, other)",
    "huggingface": "Fine-tuned weights (4 classes: clothing, book, furniture, other)",
    "coco": "Public COCO weights (80 classes). The fine-tuned weights are not included in this repository.",
}


def build_ui(detector: Detector, examples_dir: Path | None = None) -> gr.Blocks:
    def run(image: Image.Image | None, threshold: float):
        if image is None:
            raise gr.Error("Please upload an image first.")
        result = detector.detect(image.convert("RGB"), threshold=threshold)
        rows = [
            [d.label, f"{d.confidence:.2f}", d.box.x_center, d.box.y_center, d.box.width, d.box.height]
            for d in result.detections
        ]
        summary = f"{len(result.detections)} object(s) detected in {result.processing_time_ms:.0f} ms"
        return annotate(image, result), rows, summary

    examples = []
    if examples_dir and examples_dir.is_dir():
        examples = [
            [str(p), 0.4] for p in sorted(examples_dir.iterdir()) if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]

    with gr.Blocks(title="RF-DETR object detection") as demo:
        gr.Markdown(
            "# RF-DETR object detection\n"
            "Detects the objects in a second-hand listing photo, so each one can become its own listing.\n\n"
            f"**Model:** {MODE_TEXT.get(detector.mode, detector.mode)}"
        )
        with gr.Row():
            with gr.Column():
                image_in = gr.Image(type="pil", label="Photo")
                threshold = gr.Slider(
                    0.1, 0.9, value=detector.settings.threshold, step=0.05, label="Confidence threshold"
                )
                button = gr.Button("Detect", variant="primary")
            with gr.Column():
                image_out = gr.Image(type="pil", label="Detections")
                summary = gr.Markdown()
        table = gr.Dataframe(
            headers=["label", "confidence", "x_center", "y_center", "width", "height"],
            label="Boxes (normalised coordinates)",
            interactive=False,
        )
        button.click(run, [image_in, threshold], [image_out, table, summary])
        if examples:
            gr.Examples(examples, [image_in, threshold])
        gr.Markdown(
            "REST API: [`/docs`](/docs) · Source: [GitHub](https://github.com/youssef922/rfdetr-object-detection)"
        )
    return demo
