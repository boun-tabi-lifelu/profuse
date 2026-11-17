# 🚀 Using the profuse Docker Images (CPU & GPU)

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

The published images may lag behind the repository; build them locally (below) to get the current code.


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


# 👩‍💻 For Developers: Using `docker compose`

`containers/docker-compose.yml` defines four services. Paths in it are relative to `containers/`: the build context is
the repository root, and the repository's `data/` folder is mounted at `/data` (`PROFUSE_DATA_DIR` in the images).

| Service | Image | What it does |
|---|---|---|
| `profuse` | `profuse:gpu` | GPU image with one GPU |
| `profuse-cpu` | `profuse:cpu` | CPU image |
| `profuse-tests-cpu` | `profuse:cpu` | runs `pytest` on the mounted repository (profile `test`) |
| `profuse-tests-gpu` | `profuse:gpu` | the same on the GPU image, without tests marked `integration` (profile `test`) |

## Build both images

```bash
docker compose -f containers/docker-compose.yml build profuse profuse-cpu
```

## Run a shell

```bash
docker compose -f containers/docker-compose.yml run --rm profuse /bin/bash       # GPU
docker compose -f containers/docker-compose.yml run --rm profuse-cpu /bin/bash   # CPU
```

## Run the tests

```bash
docker compose -f containers/docker-compose.yml --profile test run --rm profuse-tests-cpu
```

The test services mount the repository at `/app` and so test the current code. The `profuse` and `profuse-cpu`
services run the code copied into the image at build time: rebuild them after changes.
