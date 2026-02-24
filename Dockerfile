FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY __init__.py .
COPY arangodb_impl.py .
COPY demo.py .
COPY tests/ ./tests/
COPY data/ ./data/

# Copy ArangoDB implementation INTO the installed lightrag package so relative imports work
RUN LIGHTRAG_PATH=$(python -c "import lightrag; print(lightrag.__path__[0])") && \
    cp /app/arangodb_impl.py ${LIGHTRAG_PATH}/kg/arangodb_impl.py && \
    cp /app/__init__.py ${LIGHTRAG_PATH}/kg/__init__.py && \
    echo "Copied arangodb_impl.py and __init__.py to ${LIGHTRAG_PATH}/kg/"

# Create working directory for LightRAG
RUN mkdir -p /app/working_dir

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV ARANGO_HOST=http://arangodb:8529

# Expose port for potential API/web interface
EXPOSE 8000

# Default command - can be overridden
CMD ["python", "demo.py"]
