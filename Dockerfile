FROM python:3.13-slim

# Hugging Face Spaces runs containers as user 1000
RUN useradd -m -u 1000 user
USER user
ENV PATH=/home/user/.local/bin:$PATH
WORKDIR /home/user/app

# CPU-only torch keeps gigabytes of GPU libraries out of the image
RUN pip install --no-cache-dir torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .
# Downloads the embedding model and builds the index, so the container starts ready
RUN python -m ingest sample_data

ENV HF_HUB_OFFLINE=1 DAILY_QUESTION_LIMIT=200
EXPOSE 7860
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
