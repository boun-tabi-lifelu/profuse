# 🚀 Using the Profuse Docker Images (CPU & GPU)

This project provides two Docker images:

* **CPU version:** `gokceuludogan/profuse:latest-cpu`
* **GPU version:** `gokceuludogan/profuse:latest-gpu`

Both images include:

* the `profuse` command-line tool and all functionalities
* MMseqs2
* Foldseek
* DIAMOND
* BLAST+
* CD-HIT

You can use the images directly from Docker Hub **without building anything** or build/push your own versions if needed.


# 🔧 How to Build the Images (Optional)

If you ever want to rebuild locally:

### Build CPU image

```bash
docker build -f containers/Dockerfile.cpu -t profuse:cpu .
```

### Build GPU image

```bash
docker build -f containers/Dockerfile.gpu -t profuse:gpu .
```


# 📦  How to Push the Images to Docker Hub (Optional)

1. Login to Docker Hub:

```bash
docker login
```

2. Tag your local images:

```bash
docker tag profuse:cpu gokceuludogan/profuse:latest-cpu
docker tag profuse:gpu gokceuludogan/profuse:latest-gpu
```

3. Push them:

```bash
docker push gokceuludogan/profuse:latest-cpu
docker push gokceuludogan/profuse:latest-gpu
```

---

# ⬇️ How to Pull the Images (Recommended)

You can use the published images directly:

### Pull CPU version

```bash
docker pull gokceuludogan/profuse:latest-cpu
```

### Pull GPU version

```bash
docker pull gokceuludogan/profuse:latest-gpu
```

---

# ▶️  How to Run the Containers

### A. Run CPU container

Run the `profuse` command:

```bash
docker run --rm -it gokceuludogan/profuse:latest-cpu profuse --help
```

Open a shell inside the container:

```bash
docker run --rm -it gokceuludogan/profuse:latest-cpu /bin/bash
```

Mount a local `data/` folder:

```bash
docker run --rm -it \
    -v "$(pwd)/data:/data" \
    -e PROFUSE_DATA_DIR=/data \
    gokceuludogan/profuse:latest-cpu \
    /bin/bash
```

---

### Run GPU container

Your system must have:

* NVIDIA GPU
* NVIDIA drivers installed
* NVIDIA container runtime (`nvidia-container-toolkit`)

Run `profuse` on GPU:

```bash
docker run --rm -it \
    --gpus all \
    gokceuludogan/profuse:latest-gpu \
    profuse --help
```

Open a GPU-enabled shell:

```bash
docker run --rm -it \
    --gpus all \
    gokceuludogan/profuse:latest-gpu \
    /bin/bash
```

With data mount:

```bash
docker run --rm -it \
    --gpus all \
    -v "$(pwd)/data:/data" \
    -e PROFUSE_DATA_DIR=/data \
    gokceuludogan/profuse:latest-gpu \
    /bin/bash
```

---

# 📂 Tools Available Inside the Container

Once inside the shell, you can run:

```bash
profuse --help
foldseek
mmseqs
diamond
blastp
cd-hit
```

Everything is preinstalled and ready to use.


# 👩‍💻 For Developers: Using `docker-compose`

Developers who work on the Profuse codebase can use **docker-compose** to build and run both CPU and GPU dev containers.

Your `docker-compose.yml` might look like:

```yaml
services:
  profuse:
    build:
      context: .
      dockerfile: Dockerfile.gpu
    image: profuse:gpu-dev
    platform: linux/amd64
    volumes:
      - .:/app
      - ./data:/data
    environment:
      - CUDA_VISIBLE_DEVICES=0
      - PYTHONUNBUFFERED=1
      - PROFUSE_DATA_DIR=/data
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]

  profuse-cpu:
    build:
      context: .
      dockerfile: Dockerfile.cpu
    image: profuse:cpu-dev
    platform: linux/amd64
    volumes:
      - .:/app
      - ./data:/data
    environment:
      - PYTHONUNBUFFERED=1
      - PROFUSE_DATA_DIR=/data
```


## Build both dev images

```bash
docker compose build
```

## Run GPU dev shell

```bash
docker compose run --rm profuse /bin/bash
```

## Run CPU dev shell

```bash
docker compose run --rm profuse-cpu /bin/bash
```

Both developer containers:

* mount the **current code** (`.` -> `/app`)
* mount the **data folder**
* rebuild quickly after changes
* give you a fresh environment for debugging, developing, and testing


