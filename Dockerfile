FROM python:3.13-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY requirements.txt .
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir --index-url "$TORCH_INDEX" torch==2.11.0 && \
    pip install --no-cache-dir -r requirements.txt boto3 && \
    useradd --create-home worker && chown worker /app
COPY *.py pilot.sha256 ./
USER worker
RUN python -m unittest
ENTRYPOINT ["python","cloud_job.py"]
