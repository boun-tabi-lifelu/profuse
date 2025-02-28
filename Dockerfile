# Use CUDA base image for GPU support
FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    DOCKER_DEFAULT_PLATFORM=linux/amd64

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    python3.10-venv \
    wget \
    git \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip and setuptools
RUN python3.10 -m pip install --no-cache-dir --upgrade pip && \
    python3.10 -m pip install --no-cache-dir --upgrade "setuptools>=61"

# Install Foldseek
RUN wget https://dev.mmseqs.com/foldseek/foldseek-linux-gpu.tar.gz \
    && tar xvzf foldseek-linux-gpu.tar.gz \
    && mv foldseek /usr/local/ \
    && rm -rf foldseek-linux-gpu.tar.gz \
    && chmod +x /usr/local/foldseek/bin/*  # Ensure executables have proper permissions

# Add Foldseek to PATH
# Potentially overwritten by some file while creating container
# ENV PATH="/usr/local/foldseek/bin:${PATH}"

# Create and set working directory
WORKDIR /app

# Copy project files
COPY . /app/

# Install project dependencies
RUN python3.10 -m pip install --no-cache-dir .

# Create data directory
RUN mkdir -p /data

# Set environment variables for data directory
ENV PROFUSE_DATA_DIR=/data

# Default command
ENTRYPOINT ["profuse"]
CMD ["--help"] 