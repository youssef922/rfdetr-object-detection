---
title: RF-DETR Object Detection
emoji: 🛋️
colorFrom: yellow
colorTo: red
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Detect clothing, books and furniture in listing photos
---

# RF-DETR object detection - live demo

Fine-tuned **RF-DETR Medium** that finds the objects in a second-hand listing photo
(clothing, books, furniture, other), so each one can be turned into its own listing.

- Upload a photo, adjust the confidence threshold, get the boxes.
- REST API documented at [`/docs`](/docs).
- Source code: <https://github.com/youssef922/rfdetr-object-detection>

The model weights live in a **private** model repository and are loaded at start-up with a secret token:
the demo can be used, but the weights cannot be downloaded.
