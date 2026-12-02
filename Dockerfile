FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    APP_HOST=0.0.0.0 \
    APP_PORT=5001

WORKDIR /app

# Dependencies first: this layer is cached until requirements.txt changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# No secrets are baked into the image. Pass them at run time:
#   docker run -d -p 5001:5001 --env-file .env.docker spamham
# (.env.docker: KEY=value lines WITHOUT quotes - Docker keeps quotes literally)
# On EC2 prefer an IAM role and leave the AWS_* variables out entirely.
RUN useradd --create-home appuser && mkdir -p /app/logs /app/artifact /app/model_store && chown -R appuser /app
USER appuser

EXPOSE 5001
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5001/health', timeout=4)" || exit 1

CMD ["python", "app.py"]
