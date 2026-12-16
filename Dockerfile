FROM python:3.11-slim

RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    TOKENIZERS_PARALLELISM=false \
    CODEATLAS_RUNTIME=onnx \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY --chown=user:user requirements-cloud.txt .
RUN pip install --no-cache-dir -r requirements-cloud.txt

USER user

# Pre-bake quantized INT8 ONNX models (~57 MB total) so startup is <3s and RAM stays ~230 MB
RUN python -c "from huggingface_hub import hf_hub_download; \
    hf_hub_download('Xenova/bge-small-en-v1.5', 'onnx/model_quantized.onnx'); \
    hf_hub_download('Xenova/bge-small-en-v1.5', 'tokenizer.json'); \
    hf_hub_download('Xenova/ms-marco-MiniLM-L-6-v2', 'onnx/model_quantized.onnx'); \
    hf_hub_download('Xenova/ms-marco-MiniLM-L-6-v2', 'tokenizer.json')"

COPY --chown=user:user backend ./backend
COPY --chown=user:user data ./data
COPY --chown=user:user scripts ./scripts

EXPOSE 10000

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-10000}"]
