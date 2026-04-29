#!/usr/bin/env python3
"""Profile trimmed vs untrimmed residue memmap training steps.

This avoids ProteinDatasetManager and benchmark preprocessing. It samples protein
ids directly from a residue memmap index, creates synthetic sequences/labels, then
times:

  1. fetching synthetic batches from a DataLoader
  2. loading/padding residue embeddings through ProteinFeaturizer
  3. one CNN training step (forward + BCE loss + backward + optimizer step)

The untrimmed mode keeps the full stored residue tensor but still passes real
sequence lengths to the CNN via batch.lengths, so padded tokens are masked at
pooling time.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from profuse.features.featurizer import ProteinFeaturizer, ProteinFeaturizerConfig
from profuse.features.precomputed_config import PrecomputedEmbeddingConfig
from profuse.models.encoders.sequence.cnn import ProteinCNNEncoder
from profuse.models.prediction_heads.classifier import FunctionPredictionHead
from profuse.models.schema.inputs import BatchProteinInput


@dataclass(frozen=True)
class SyntheticRecord:
    protein_id: str
    sequence: str


class SyntheticProteinDataset(Dataset):
    def __init__(self, records: list[SyntheticRecord]) -> None:
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> SyntheticRecord:
        return self.records[idx]


def collate(records: list[SyntheticRecord]) -> BatchProteinInput:
    return BatchProteinInput(
        protein_ids=[record.protein_id for record in records],
        sequences=[record.sequence for record in records],
        features={},
    )


class ProfileModel(torch.nn.Module):
    def __init__(
        self,
        *,
        embedding_dim: int,
        output_dim: int,
        hidden_dim: int,
        feature_key: str,
    ) -> None:
        super().__init__()
        self.encoder = ProteinCNNEncoder(
            in_channels=embedding_dim,
            nb_filters=hidden_dim,
            min_kernel=8,
            max_kernel=128,
            step=8,
            initializer="glorot_normal",
            default_feature_key=feature_key,
        )
        self.head = FunctionPredictionHead(
            input_dim=self.encoder.output_dim,
            output_dim=output_dim,
            hidden_dims=[],
            dropout=0.0,
        )

    def forward(self, batch: BatchProteinInput) -> torch.Tensor:
        protein_repr = self.encoder(batch)
        return self.head(protein_repr).logits


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def elapsed_since(start: float, device: torch.device) -> float:
    sync(device)
    return time.perf_counter() - start


def summarize(values: list[float]) -> str:
    return (
        f"total={sum(values):.4f}s "
        f"mean={statistics.mean(values):.4f}s "
        f"median={statistics.median(values):.4f}s "
        f"max={max(values):.4f}s"
    )


def load_records(
    index_path: Path,
    *,
    count: int,
    seed: int,
    min_len: int,
    max_len: int,
) -> list[SyntheticRecord]:
    with index_path.open("r", encoding="utf-8") as handle:
        meta = json.load(handle)

    items = list(meta["index"].items())
    rng = random.Random(seed)
    rng.shuffle(items)

    records: list[SyntheticRecord] = []
    for protein_id, entry in items:
        stored_len = int(entry["length"])
        if stored_len <= 0:
            continue
        hi = min(max_len, stored_len)
        if hi < min_len:
            continue
        real_len = rng.randint(min_len, hi)
        records.append(SyntheticRecord(protein_id=protein_id, sequence="A" * real_len))
        if len(records) >= count:
            break

    if len(records) < count:
        raise ValueError(
            f"Only found {len(records)} usable ids in {index_path}; requested {count}."
        )
    return records


def make_featurizer(
    *,
    cache_dir: Path,
    base_name: str,
    feature_key: str,
    trim: bool,
    device: torch.device,
) -> ProteinFeaturizer:
    cfg = ProteinFeaturizerConfig(
        mode="sequence",
        precomputed_cfg=PrecomputedEmbeddingConfig(
            feature_key=feature_key,
            level="residue",
            backend="memmap",
            cache_dir=str(cache_dir),
            base_name=base_name,
            build_if_missing=False,
        ),
        trim_residue_to_sequence=trim,
        device=str(device),
    )
    return ProteinFeaturizer(cfg).to(device)


def run_mode(
    *,
    name: str,
    trim: bool,
    records: list[SyntheticRecord],
    args: argparse.Namespace,
    device: torch.device,
    embedding_dim: int,
) -> dict[str, list[float]]:
    print(f"\nmode={name} trim_residue_to_sequence={trim}", flush=True)
    featurizer = make_featurizer(
        cache_dir=args.cache_dir,
        base_name=args.base_name,
        feature_key=args.feature_key,
        trim=trim,
        device=device,
    )
    model = ProfileModel(
        embedding_dim=embedding_dim,
        output_dim=args.output_dim,
        hidden_dim=args.hidden_dim,
        feature_key=args.feature_key,
    ).to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = torch.nn.BCEWithLogitsLoss()

    loader = DataLoader(
        SyntheticProteinDataset(records),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate,
        pin_memory=device.type == "cuda",
    )

    if args.warmup_batches > 0:
        warmup_iter = iter(loader)
        for warmup_idx in range(args.warmup_batches):
            try:
                batch = next(warmup_iter)
            except StopIteration:
                break
            batch = featurizer(batch)
            labels = torch.zeros(
                (len(batch.protein_ids), args.output_dim),
                device=device,
                dtype=torch.float32,
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            sync(device)
            print(f"warmup={warmup_idx + 1}", flush=True)

    fetch_times: list[float] = []
    feature_times: list[float] = []
    step_times: list[float] = []
    total_times: list[float] = []
    peak_allocated_mb: list[float] = []
    peak_reserved_mb: list[float] = []
    real_lengths: list[int] = []
    padded_lengths: list[int] = []

    step_idx = 0
    for epoch in range(args.epochs):
        iterator = iter(loader)
        for batch_in_epoch in range(args.batches):
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            total_start = time.perf_counter()

            t0 = time.perf_counter()
            batch = next(iterator)
            fetch_times.append(elapsed_since(t0, device))

            t1 = time.perf_counter()
            batch = featurizer(batch)
            feature_times.append(elapsed_since(t1, device))

            feat = batch.features[args.feature_key]
            lengths = batch.features[f"{args.feature_key}__lengths"]
            real_lengths.extend(int(x) for x in lengths.cpu())
            padded_lengths.append(int(feat.shape[1]))

            labels = torch.zeros(
                (len(batch.protein_ids), args.output_dim),
                device=device,
                dtype=torch.float32,
            )
            labels[:, step_idx % args.output_dim] = 1.0

            t2 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            step_times.append(elapsed_since(t2, device))
            if device.type == "cuda":
                peak_allocated_mb.append(
                    torch.cuda.max_memory_allocated(device) / 1024 / 1024
                )
                peak_reserved_mb.append(
                    torch.cuda.max_memory_reserved(device) / 1024 / 1024
                )

            total_times.append(elapsed_since(total_start, device))
            step_idx += 1
            print(
                f"epoch={epoch + 1} batch={batch_in_epoch + 1} "
                f"padded_L={feat.shape[1]} mean_real_L={float(lengths.float().mean()):.1f} "
                f"fetch={fetch_times[-1]:.4f}s "
                f"features={feature_times[-1]:.4f}s "
                f"step={step_times[-1]:.4f}s "
                f"total={total_times[-1]:.4f}s "
                f"peak_alloc={peak_allocated_mb[-1] if peak_allocated_mb else 0.0:.1f}MiB "
                f"peak_reserved={peak_reserved_mb[-1] if peak_reserved_mb else 0.0:.1f}MiB",
                flush=True,
            )

    print("summary", flush=True)
    print(f"  fetch:    {summarize(fetch_times)}", flush=True)
    print(f"  features: {summarize(feature_times)}", flush=True)
    print(f"  step:     {summarize(step_times)}", flush=True)
    print(f"  total:    {summarize(total_times)}", flush=True)
    print(
        f"  lengths: real_mean={statistics.mean(real_lengths):.1f} "
        f"padded_mean={statistics.mean(padded_lengths):.1f}",
        flush=True,
    )
    if peak_allocated_mb:
        print(
            f"  cuda_peak: allocated_max={max(peak_allocated_mb):.1f}MiB "
            f"allocated_median={statistics.median(peak_allocated_mb):.1f}MiB "
            f"reserved_max={max(peak_reserved_mb):.1f}MiB "
            f"reserved_median={statistics.median(peak_reserved_mb):.1f}MiB",
            flush=True,
        )

    return {
        "fetch": fetch_times,
        "features": feature_times,
        "step": step_times,
        "total": total_times,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/embedding_store/profuse-cafa5-esm1b-residue-all-memmap"),
    )
    parser.add_argument("--base-name", default="embeddings")
    parser.add_argument("--feature-key", default="esm1b")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--batches", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--warmup-batches", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--output-dim", type=int, default=512)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--min-real-len", type=int, default=64)
    parser.add_argument("--max-real-len", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--mode",
        choices=("both", "trimmed", "untrimmed"),
        default="both",
        help="Which residue length mode to profile.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    index_path = args.cache_dir / f"{args.base_name}_index.json"
    with index_path.open("r", encoding="utf-8") as handle:
        meta = json.load(handle)
    embedding_dim = int(meta["embedding_dim"])

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.set_device(0)

    records = load_records(
        index_path,
        count=args.batch_size * args.batches,
        seed=args.seed,
        min_len=args.min_real_len,
        max_len=args.max_real_len,
    )

    print(
        {
            "device": str(device),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "cache_dir": str(args.cache_dir),
            "embedding_dim": embedding_dim,
            "records": len(records),
            "batch_size": args.batch_size,
            "batches": args.batches,
            "epochs": args.epochs,
            "output_dim": args.output_dim,
            "hidden_dim": args.hidden_dim,
        },
        flush=True,
    )

    trim_stats = None
    untrim_stats = None
    if args.mode in {"both", "trimmed"}:
        trim_stats = run_mode(
            name="trimmed",
            trim=True,
            records=records,
            args=args,
            device=device,
            embedding_dim=embedding_dim,
        )
    if args.mode in {"both", "untrimmed"}:
        untrim_stats = run_mode(
            name="untrimmed",
            trim=False,
            records=records,
            args=args,
            device=device,
            embedding_dim=embedding_dim,
        )

    if trim_stats is not None and untrim_stats is not None:
        print("\ncomparison", flush=True)
        for key in ("features", "step", "total"):
            trimmed = sum(trim_stats[key])
            untrimmed = sum(untrim_stats[key])
            ratio = untrimmed / trimmed if trimmed > 0 else float("inf")
            print(
                f"  {key}: trimmed={trimmed:.4f}s untrimmed={untrimmed:.4f}s "
                f"ratio={ratio:.2f}x",
                flush=True,
            )


if __name__ == "__main__":
    main()
