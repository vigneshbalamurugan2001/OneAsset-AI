# Adaptive Media Demo

Small demo showing an image upload server that performs saliency + face-aware cropping to produce target-aspect variants.

Quick start

1. Create a virtual environment and activate it.

Windows (PowerShell):
```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r demo_adaptive_media/requirements.txt
python demo_adaptive_media/app.py
```

2. Open http://localhost:5000 in your browser, upload an image and choose an aspect ratio.

Notes
- The demo uses OpenCV's saliency (from opencv-contrib) and a Haar cascade for face detection. If saliency is unavailable the server falls back to a center-crop.
- This is a minimal prototype — for production you should add caching, async processing, authentication, rate limiting, batching, and better models for saliency/semantic understanding.
