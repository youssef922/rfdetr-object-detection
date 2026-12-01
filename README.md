# RF-DETR object detection for second-hand listings

[![CI](https://github.com/youssef922/rfdetr-object-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/youssef922/rfdetr-object-detection/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![Model](https://img.shields.io/badge/model-RF--DETR%20Medium-2E86AB)
![License](https://img.shields.io/badge/code-MIT-green)

🇫🇷 [Version française](README.fr.md)

> [!IMPORTANT]
> **Professional project - partially confidential.**
> Built for **Valoca**, a start-up developing a local second-hand marketplace app.
> The training data, the fine-tuned weights and the rest of the production pipeline belong to the company and are **not published**.
> This repository contains **my own contribution**, the object detection model, rewritten as a standalone service.
> The [gallery](#on-photos-it-has-never-seen) shows the real fine-tuned model on new photos; the Docker image in this
> repository runs the same code with public COCO weights.

## The problem

Creating a listing is the main point of friction in a second-hand app: users photograph several items at once
(a pile of clothes, a shelf of books) and have to cut, sort and describe each one by hand.
Valoca wanted to **pre-fill listings automatically from photos**. The first step, which I was in charge of,
is to **find every object in the photo and its category**, so each one can become its own listing.

```mermaid
flowchart LR
    A[Listing photo] --> B["<b>Object detection</b><br/>RF-DETR Medium<br/>(this repository)"]
    B -->|one crop per object| C[Item classification]
    C --> D[Grouping photos<br/>of the same item]
    D --> E[Pre-filled listing]
    style B fill:#2E86AB,color:#fff
```

<table>
<tr>
<td width="34%"><img src="docs/images/valoca_listing_screen.png" alt="Valoca listing creation screen"></td>
<td>

**Where the detection ends up.** In the Valoca app, each object found in the user's photos becomes an
"Article" tab with its own pre-filled listing: title, category, price, photos of the same item grouped together.
The user only checks and confirms.

Detection is the first link of this chain: an object that is not detected never becomes a listing.

<sub>Listing creation screen of the Valoca app (design by Valoca, shown with the company's permission).
The front end was outside the scope of our project.</sub>

</td>
</tr>
</table>

## Results

Fine-tuned **RF-DETR Medium** (33 M parameters), 4 classes, evaluated on **45 held-out test images (284 objects)**
that were never used for training. Precision, recall and F1 at confidence 0.4 and IoU 0.5; AP and mAP COCO-style.

| | Objects | Precision | Recall | F1 | AP@0.5 |
|---|---:|---:|---:|---:|---:|
| **All classes** | **284** | **0.923** | **0.923** | **0.923** | **0.815** (mAP) |
| clothing | 68 | 0.893 | 0.985 | 0.937 | 0.922 |
| book | 200 | 0.968 | 0.915 | 0.941 | 0.979 |
| furniture | 10 | 0.769 | 1.000 | 0.870 | 1.000 |
| other | 6 | 0.286 | 0.333 | 0.308 | 0.361 |

**mAP@[.5:.95] = 0.711** · **20 images/s** on an NVIDIA T4 GPU.

<p align="center"><img src="docs/images/per_class_metrics.png" width="640" alt="Per-class precision, recall and AP@0.5"></p>

**Reading the numbers.** The three target categories all reach an AP@0.5 above 0.92, with recall close to 1 on
clothing and furniture: the model rarely misses an item, which mattered most for the product (a missed item is a
missing listing). The global mAP is pulled down by `other`, a catch-all class for any object that is not clothing,
a book or furniture: very heterogeneous by design and with very few examples, so it is the first thing to improve
(see [Next steps](#limits-and-next-steps)). With only 10 furniture and 6 "other" objects in the test set, the
per-class scores of these two classes should be read as indications rather than precise measures.

## On photos it has never seen

The fine-tuned model run on 16 freely licensed photos from Wikimedia Commons, **none of them from the training or
test data** (~80 ms per image on a T4). All 16 results, including the failures, are in
[`docs/gallery/detections.json`](docs/gallery/detections.json).

**Where it works**

<table>
<tr>
<td width="33%"><img src="docs/gallery/books_2.jpg" alt="13 stacked books detected one by one"><br><sub>13 stacked books, found one by one</sub></td>
<td width="33%"><img src="docs/gallery/clothes_2.jpg" alt="17 folded t-shirts on shop shelves"><br><sub>17 folded t-shirts on shop shelves</sub></td>
<td width="33%"><img src="docs/gallery/clothes_3.jpg" alt="Baby clothes laid out on a sofa"><br><sub>Baby clothes laid out, a typical listing photo</sub></td>
</tr>
<tr>
<td><img src="docs/gallery/books_3.jpg" alt="Books stacked on a desk"><br><sub>Books on a desk, ignoring the lamps</sub></td>
<td><img src="docs/gallery/furniture_1.jpg" alt="Chair"><br><sub>A chair, and the one cut off at the edge</sub></td>
<td><img src="docs/gallery/furniture_4.jpg" alt="Leather sofa"><br><sub>A sofa</sub></td>
</tr>
</table>

**Where it fails**, and why

<table>
<tr>
<td width="33%"><img src="docs/gallery/mixed_3.jpg" alt="Charity shop: clothes found, books on shelves missed"><br><sub>Charity shop: the clothes are found, the <b>books on shelves are not</b>. The training books were lying flat or stacked, never seen spine-out on a shelf.</sub></td>
<td width="33%"><img src="docs/gallery/furniture_3.jpg" alt="Bedroom: chair found, dresser missed"><br><sub>The chair is found, but <b>the dresser is missed</b>: with only ~100 furniture images, rarer furniture types are not learned yet.</sub></td>
<td width="33%"><img src="docs/gallery/mixed_1.jpg" alt="Living room: furniture found, TV labelled book"><br><sub>Sofa, armchair, coffee table and cabinet are right, but <b>the TV is labelled "book"</b>: a flat rectangle is all the model knows outside its 3 classes.</sub></td>
</tr>
</table>

These failures point to the same fix as the `other` class: more varied training data (books on shelves, more furniture
types, everyday objects as negatives).

<sub>Photos: Wikimedia Commons, see [credits and licences](docs/gallery/CREDITS.md). Annotated versions of CC BY-SA
photos are shared under the same licence.</sub>

## RF-DETR vs YOLO, on the same data

To check the model choice, I trained **YOLO11m** (Ultralytics, ~20 M parameters, COCO pre-trained) on exactly the
same training split and evaluated both models with the same code, on the same 45 test images and the same T4 GPU.
YOLO was given its standard recipe and a larger budget: up to 50 epochs with early stopping (patience 10), against 20 for
RF-DETR. Training stopped by itself at **epoch 41** (8 minutes on the T4), so YOLO had converged.

<p align="center"><img src="docs/images/rfdetr_vs_yolo.png" width="640" alt="RF-DETR vs YOLO11m on the same test set"></p>

| | Precision | Recall | F1 | mAP@0.5 | mAP@[.5:.95] | Speed (T4) |
|---|---:|---:|---:|---:|---:|---:|
| **RF-DETR Medium** | **0.923** | **0.923** | **0.923** | **0.815** | **0.711** | 20 img/s |
| YOLO11m | 0.862 | 0.750 | 0.802 | 0.571 | 0.445 | **52 img/s** |

- **RF-DETR is clearly more accurate**, especially on recall (0.92 vs 0.75): YOLO missed 24 of the 68 clothing items,
  RF-DETR only one. With ~300 training images, the strong pre-trained DINOv2 backbone of RF-DETR makes the difference.
- **YOLO is 2.6× faster.** For this product, that does not matter: a listing photo is processed once, and 50 ms per
  image is already instant for the user. Accuracy was the priority.
- Reproducible: [`notebooks/compare_rfdetr_yolo.ipynb`](notebooks/compare_rfdetr_yolo.ipynb) (Colab, ~15 min),
  raw numbers in [`docs/results/comparison.json`](docs/results/comparison.json).

## My contribution

- **Data**: took part in the manual annotation of the photos with TagiFly (bounding boxes, shared by the team), wrote the conversion
  scripts from TagiFly JSON to YOLO format, cleaned the annotations and built **balanced splits**
  (313 training images, evenly spread across clothing, books and furniture; 70 / 20 / 10 train / val / test).
- **Model selection**: RF-DETR Medium was kept over YOLO for two reasons:
  - **accuracy**: higher mAP on the published COCO benchmarks, confirmed on our own data
    ([comparison above](#rf-detr-vs-yolo-on-the-same-data): F1 0.92 vs 0.80);
  - **licensing**: RF-DETR is **Apache 2.0**, free for commercial use, whereas YOLO requires a paid enterprise
    licence for a closed-source product. For a start-up, that settled it.
- **Training**: fine-tuned from COCO weights on Google Colab (Tesla T4), about one hour per run, with mixed precision
  (bf16) and early stopping.
- **Evaluation**: wrote my own evaluation script (precision, recall, F1, IoU, AP and mAP per class, FPS) and used
  it to pick the best of three checkpoints (best total, best regular, EMA).
- **Integration**: wrote the detection module that turns the model output into normalised boxes and crops for
  the next stages of the pipeline. This repository is a clean rewrite of it as a standalone service
  (REST API + web demo + Docker + tests + CI).

<details>
<summary><b>Training configuration</b></summary>

| Parameter | Value |
|---|---|
| Base model | RF-DETR Medium, pre-trained on COCO |
| Epochs | 20 (early stopping enabled) |
| Batch size × gradient accumulation | 8 × 4 (effective 32) |
| Learning rate | 1e-3 |
| Resolution | 544 |
| Precision | bf16 mixed precision |
| Hardware | Google Colab, NVIDIA Tesla T4 |
| Checkpoint kept | `best_total` (best F1 and best mAP@[.5:.95] of the three) |

</details>

## Try it

### 1. Locally with Docker, one command

```bash
docker run --rm -p 7860:7860 ghcr.io/youssef922/rfdetr-object-detection
```

The image is pre-built by the CI (no build, no clone, CPU only). Once the log says *Model loaded and warmed up*:

- Web demo: <http://localhost:7860>
- REST API (Swagger): <http://localhost:7860/docs>

Without fine-tuned weights, the service uses the **public COCO weights** (80 everyday classes), so the whole stack
can be run and inspected by anyone. If you have a checkpoint, put it in `weights/checkpoint_best_total.pth`
and restart: it is picked up automatically
(or mount it: `docker run -p 7860:7860 -v ./weights:/app/weights:ro ghcr.io/youssef922/rfdetr-object-detection`).
To build the image yourself instead: `git clone` this repository, then `docker compose up --build`.

### 2. REST API

```bash
# Upload a file
curl -X POST http://localhost:7860/api/detect/upload -F "file=@photo.jpg" -F "threshold=0.4"

# Or send base64 / a URL as JSON
curl -X POST http://localhost:7860/api/detect \
     -H "Content-Type: application/json" \
     -d '{"image_url": "https://example.com/photo.jpg", "return_crops": false}'
```

```json
{
  "model": "local",
  "image_width": 1080,
  "image_height": 1440,
  "processing_time_ms": 412.7,
  "detections": [
    {
      "id": "obj_000",
      "label": "clothing",
      "class_id": 0,
      "confidence": 0.9312,
      "box": { "x_center": 0.31, "y_center": 0.27, "width": 0.38, "height": 0.33 },
      "crop_base64": null
    }
  ]
}
```

Boxes are normalised to `[0, 1]` (centre, width, height), the same convention as YOLO labels.
Set `return_crops: true` to also receive a JPEG crop of each object, ready for the next stage of the pipeline.

## How it works

| Part | Choice |
|---|---|
| Model | RF-DETR Medium (DINOv2 backbone, transformer detector without NMS) |
| Weights | local file → private Hugging Face repo → public COCO, in that order (`src/detector/config.py`) |
| API | FastAPI, image as file upload, base64 or URL; URL input is restricted to public hosts and 15 MB |
| Web demo | Gradio, mounted on the same server as the API |
| Packaging | CPU Docker image with healthcheck, non-root user, weights mounted as a read-only volume |
| Quality | pytest (the model is replaced by a fake backend, so tests run in seconds without weights), ruff, GitHub Actions |
| Safety | CI job that fails if a weights file is ever committed |

```
src/detector/
├── config.py     # settings from environment variables, choice of weights
├── model.py      # RF-DETR wrapper: lazy loading, post-processing, normalised boxes
├── image_io.py   # image loading (bytes, base64, URL) with size and host checks
├── api.py        # FastAPI app + Gradio mounted at /
├── ui.py         # web demo
├── draw.py       # box rendering
└── schemas.py    # request / response models
tests/            # API, detector and UI tests
notebooks/        # model comparison and gallery notebooks (Colab)
```

### Development

```bash
pip install -r requirements-dev.txt
pytest
ruff check src tests
```

To run the real model outside Docker: `pip install torch --index-url https://download.pytorch.org/whl/cpu`,
then `pip install -r requirements.txt` and `PYTHONPATH=src uvicorn detector.api:app --port 7860`.

## Limits and next steps

- **The `other` class**: too heterogeneous for the number of examples. Options: more data, or remove it and rely on
  a confidence threshold to reject unknown objects.
- **More categories**: I also trained a 9-class version (accessories, appliances, shoes, video games…). It reached
  0.93 precision and 0.91 recall overall, but some classes, like toys, were not learned at all with the data available.
  Extending categories is mostly a data collection and annotation problem.
- **Speed on CPU**: export to ONNX and quantise for cheaper servers.

## Context

PING engineering project at [Télécom Saint-Étienne](https://www.telecom-st-etienne.fr/) (May – June 2026), carried
out by a team of four students for the start-up Valoca, with weekly sprints and a working proof of concept
delivered to the client. 👉 [Project post on LinkedIn](https://lnkd.in/p/gBMUE-VV)

## License

The code in this repository is released under the [MIT license](LICENSE).
RF-DETR is developed by Roboflow under the Apache 2.0 license.
The fine-tuned weights and the training data are not part of this repository.
