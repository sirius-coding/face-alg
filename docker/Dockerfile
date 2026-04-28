FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml README.md /app/
COPY src /app/src
COPY models /app/models
RUN pip install --no-cache-dir -e .

EXPOSE 8000
CMD ["uvicorn", "face_alg.main:app", "--host", "0.0.0.0", "--port", "8000"]
