FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models/hf YOLO_CONFIG_DIR=/models/yolo
WORKDIR /app

# CPU-only PyTorch: ~200 MB instead of ~2.5 GB with CUDA. For an NVIDIA GPU, see README.
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
# Ultralytics pulls the GUI build of OpenCV, which needs system X11/GL libraries; swap it for the headless build.
RUN pip install -r requirements.txt \
 && pip uninstall -y opencv-python \
 && pip install --force-reinstall --no-deps "opencv-python-headless>=4.9" \
 && python -c "import cv2, ultralytics, transformers; print('imports ok', cv2.__version__)"

COPY app ./app
# My fine-tuned hazard detector (about 5 MB), trained with eval/train_hazards.sh
COPY models ./models
COPY scripts ./scripts
# Bake weights into the image: the demo then runs with no internet (except the LLM API).
RUN mkdir -p /models && cd /models && python /app/scripts/fetch_models.py && mv /models/*.pt /app/ && mv /models/voices /app/voices
# From here on the container never needs Hugging Face: read the baked-in cache only.
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
COPY eval ./eval
COPY tests ./tests

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/api/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
