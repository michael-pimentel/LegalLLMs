# Use lightweight Python base image
FROM python:3.11-slim

# Prevent Python from writing pyc files and buffering stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY . .

# Create necessary runtime directories
RUN mkdir -p /app/data /app/chroma_db /app/logs

# Default port for web server
EXPOSE 8000
ENV PORT=8000

# Start FastAPI Uvicorn server
CMD ["python", "server.py"]
