# TrustSkin AI FastAPI Inference Backend — Hugging Face Spaces (Docker SDK, Port 7860)
FROM python:3.11-slim

# Non-root user required by Hugging Face Spaces
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    TRUSTSKIN_DEVICE=cpu \
    CHECKPOINTS_DIR=/app/checkpoints

WORKDIR /app

COPY --chown=user backend/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/requirements.txt

# Copy core pure-PyTorch trustskin package + backend code + lightweight assets
COPY --chown=user src /app/src
COPY --chown=user backend/app /app/app
COPY --chown=user backend/assets /app/assets
RUN mkdir -p /app/checkpoints

ENV PYTHONPATH=/app/src:/app

EXPOSE 7860
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
