"""Draw detections on an image (used by the web demo)."""

from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont

from .schemas import DetectionResponse

PALETTE = ["#E4572E", "#17BEBB", "#FFC914", "#76B041", "#7E5BEF", "#2E86AB", "#F18F01", "#C73E1D"]


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSans-Bold.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def annotate(image: Image.Image, result: DetectionResponse) -> Image.Image:
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    width, height = canvas.size
    line = max(2, round(min(width, height) / 250))
    font = _font(max(12, round(min(width, height) / 40)))

    labels = sorted({d.label for d in result.detections})
    colors = {label: PALETTE[i % len(PALETTE)] for i, label in enumerate(labels)}

    for det in result.detections:
        b = det.box
        x1 = (b.x_center - b.width / 2) * width
        y1 = (b.y_center - b.height / 2) * height
        x2 = (b.x_center + b.width / 2) * width
        y2 = (b.y_center + b.height / 2) * height
        color = colors[det.label]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line)

        text = f"{det.label} {det.confidence:.0%}"
        tx1, ty1, tx2, ty2 = draw.textbbox((0, 0), text, font=font)
        tw, th = tx2 - tx1, ty2 - ty1
        ty = y1 - th - 2 * line if y1 - th - 2 * line > 0 else y1
        draw.rectangle([x1, ty, x1 + tw + 2 * line, ty + th + 2 * line], fill=color)
        draw.text((x1 + line, ty + line - ty1), text, fill="white", font=font)
    return canvas
