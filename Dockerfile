# Use CUDA base image for GPU support
FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    wget \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install Foldseek
RUN wget https://mmseqs.com/foldseek/foldseek-linux-avx2.tar.gz \
    && tar xvzf foldseek-linux-avx2.tar.gz \
    && mv foldseek/bin/* /usr/local/bin/ \
    && rm -rf foldseek foldseek-linux-avx2.tar.gz

# Create and set working directory
WORKDIR /app

# Copy project files
COPY . /app/

# Install project dependencies
RUN pip install --no-cache-dir -e ".[gpu]"

# Create data directory
RUN mkdir -p /data

# Set environment variables for data directory
ENV PROFUSE_DATA_DIR=/data

# Default command
ENTRYPOINT ["profuse"]
CMD ["--help"] 