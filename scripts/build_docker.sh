#!/bin/bash

# Set variables
VERSION=$(grep '^version = ' pyproject.toml | cut -d'"' -f2)
DOCKER_REPO="bounlifelu"  # Replace with your Docker Hub username/organization

# Build images
echo "Building GPU image..."
docker build -t $DOCKER_REPO/profuse:$VERSION-gpu -t $DOCKER_REPO/profuse:latest-gpu .

echo "Building CPU image..."
docker build -f Dockerfile.cpu -t $DOCKER_REPO/profuse:$VERSION-cpu -t $DOCKER_REPO/profuse:latest-cpu .

# Push images if requested
if [ "$1" = "--push" ]; then
    echo "Pushing images to Docker Hub..."
    docker push $DOCKER_REPO/profuse:$VERSION-gpu
    docker push $DOCKER_REPO/profuse:latest-gpu
    docker push $DOCKER_REPO/profuse:$VERSION-cpu
    docker push $DOCKER_REPO/profuse:latest-cpu
fi 