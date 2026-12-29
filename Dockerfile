FROM python:3.10-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1

WORKDIR /app
COPY requirements-web.txt .
RUN pip install --no-cache-dir --only-binary=:all: -r requirements-web.txt
COPY app.py web_model.py ./
COPY models/frame_model.h5 models/norm.json ./models/
COPY static/css ./static/css
COPY templates ./templates
COPY demo ./demo
EXPOSE 8000
CMD ["gunicorn", "--workers=1", "--threads=2", "--timeout=60", "--bind=0.0.0.0:8000", "app:app"]
