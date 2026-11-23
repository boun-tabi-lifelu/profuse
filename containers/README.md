# profuse Docker Images (CPU and GPU)

Two images are published on Docker Hub:

* **CPU version:** `gokceuludogan/profuse:latest-cpu`
* **GPU version:** `gokceuludogan/profuse:latest-gpu`

Both images include:

* the `profuse` command-line tool
* MMseqs2
* Foldseek
* DIAMOND
* BLAST+
* CD-HIT

The published images may lag behind the repository; build them locally (below) to get the current code.

## Pull the Images

```bash
docker pull gokceuludogan/profuse:latest-cpu
docker pull gokceuludogan/profuse:latest-gpu
```

## Build the Images

From the repository root:

```bash
docker build -f containers/Dockerfile.cpu -t profuse:cpu .
docker build -f containers/Dockerfile.gpu -t profuse:gpu .
```

## Push the Images to Docker Hub

```bash
docker login
docker tag profuse:cpu gokceuludogan/profuse:latest-cpu
docker tag profuse:gpu gokceuludogan/profuse:latest-gpu
docker push gokceuludogan/profuse:latest-cpu
docker push gokceuludogan/profuse:latest-gpu
```

## Run the Containers

### CPU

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

### GPU

The host needs an NVIDIA GPU, the NVIDIA drivers and the NVIDIA container runtime (`nvidia-container-toolkit`).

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

## Tools Inside the Container

```bash
profuse --help
foldseek
mmseqs
diamond
blastp
cd-hit
```

## docker compose

`containers/docker-compose.yml` defines four services. Paths in it are relative to `containers/`: the build context is
the repository root, and the repository's `data/` folder is mounted at `/data` (`PROFUSE_DATA_DIR` in the images).

| Service | Image | What it does |
|---|---|---|
| `profuse` | `profuse:gpu` | GPU image with one GPU |
| `profuse-cpu` | `profuse:cpu` | CPU image |
| `profuse-tests-cpu` | `profuse:cpu` | runs `pytest` on the mounted repository (profile `test`) |
| `profuse-tests-gpu` | `profuse:gpu` | the same on the GPU image, without tests marked `integration` (profile `test`) |

### Build both images

```bash
docker compose -f containers/docker-compose.yml build profuse profuse-cpu
```

### Run a shell

```bash
docker compose -f containers/docker-compose.yml run --rm profuse /bin/bash       # GPU
docker compose -f containers/docker-compose.yml run --rm profuse-cpu /bin/bash   # CPU
```

### Run the tests

```bash
docker compose -f containers/docker-compose.yml --profile test run --rm profuse-tests-cpu
```

The test services mount the repository at `/app` and so test the current code. The `profuse` and `profuse-cpu`
services run the code copied into the image at build time: rebuild them after changes.
