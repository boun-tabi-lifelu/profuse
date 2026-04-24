#!/usr/bin/env python3
"""Train DeepGOPlus through three constructor paths and compare outcomes.

This script runs a tiny synthetic training loop for DeepGOPlus using:
1) BaseModel.create(...)
2) direct DeepGOPlus(...) construction
3) preset builder build_deepgoplus(...)

For each path it verifies:
- init success
- forward-pass shape sanity
- checkpoint save/load roundtrip

Example:
    python scripts/train_deepgoplus_constructor_parity.py --steps 8 --batch-size 8 --num-classes 6
"""

from __future__ import annotations

import argparse
import random
import tempfile
from dataclasses import dataclass

import torch

from profuse.models.base_model import BaseModel
from profuse.models.encoders.sequence.cnn import ProteinCNNEncoderConfig
from profuse.models.prediction_heads.classifier import FunctionHeadConfig
from profuse.models.schema.inputs import BatchProteinInput
from profuse.models.sequential.deepgoplus import (
    DeepGOPlus,
    DeepGOPlusConfig,
    DeepGOPlusPresetConfig,
    build_deepgoplus,
)

AA = "ACDEFGHIKLMNPQRSTVWY"


@dataclass
class RunResult:
    name: str
    init_ok: bool
    final_loss: float
    logits_shape: tuple[int, int]
    checkpoint_roundtrip_ok: bool


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def random_sequence(length: int) -> str:
    return "".join(random.choice(AA) for _ in range(length))


def make_batch(batch_size: int, seq_len: int, num_classes: int) -> tuple[BatchProteinInput, torch.Tensor]:
    protein_ids = [f"p{i}" for i in range(batch_size)]
    sequences = [random_sequence(seq_len) for _ in range(batch_size)]
    labels = torch.randint(0, 2, (batch_size, num_classes), dtype=torch.float32)
    batch = BatchProteinInput(
        protein_ids=protein_ids,
        sequences=sequences,
        labels=labels,
    )
    return batch, labels


def build_models(num_classes: int) -> list[tuple[str, torch.nn.Module]]:
    cnn_cfg = ProteinCNNEncoderConfig(
        in_channels=23,
        nb_filters=32,
        kernel_sizes=[8],
        min_kernel=8,
        max_kernel=8,
        step=8,
        dropout=0.0,
    )
    head_cfg = FunctionHeadConfig(
        output_dim=num_classes,
        hidden_dims=[16],
        dropout=0.0,
    )

    base_model_path = BaseModel.create(
        DeepGOPlus,
        config=DeepGOPlusConfig(
            protein_encoder=cnn_cfg,
            head=head_cfg,
            aspect="MFO",
        ),
    )

    direct_path = DeepGOPlus(
        protein_encoder=cnn_cfg,
        head=head_cfg,
        aspect="MFO",
    )

    preset_path = build_deepgoplus(
        DeepGOPlusPresetConfig(
            nb_filters=32,
            min_kernel=8,
            max_kernel=8,
            step=8,
            head_hidden=[16],
            dropout=0.0,
            num_classes=num_classes,
            aspect="MFO",
        )
    )

    return [
        ("base_model_create", base_model_path),
        ("direct_class", direct_path),
        ("preset_builder", preset_path),
    ]


def train_one(
    model: torch.nn.Module,
    *,
    steps: int,
    lr: float,
    batch_size: int,
    seq_len: int,
    num_classes: int,
) -> tuple[float, tuple[int, int]]:
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = torch.nn.BCEWithLogitsLoss()

    last_loss = 0.0
    logits_shape = (0, 0)

    for _ in range(steps):
        batch, labels = make_batch(batch_size, seq_len, num_classes)
        optimizer.zero_grad(set_to_none=True)
        out = model(batch)
        logits = out.logits
        logits_shape = tuple(logits.shape)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        last_loss = float(loss.detach().item())

    return last_loss, logits_shape


def checkpoint_roundtrip_ok(model: torch.nn.Module, num_classes: int, seq_len: int, batch_size: int) -> bool:
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = f"{tmpdir}/model.pt"
        torch.save(model.state_dict(), ckpt_path)

        loaded = DeepGOPlus.from_config(
            DeepGOPlusConfig(
                protein_encoder=ProteinCNNEncoderConfig(
                    in_channels=23,
                    nb_filters=32,
                    kernel_sizes=[8],
                    min_kernel=8,
                    max_kernel=8,
                    step=8,
                    dropout=0.0,
                ),
                head=FunctionHeadConfig(
                    output_dim=num_classes,
                    hidden_dims=[16],
                    dropout=0.0,
                ),
                aspect="MFO",
            )
        )
        loaded.load_state_dict(torch.load(ckpt_path, map_location="cpu"), strict=True)
        loaded.eval()
        with torch.no_grad():
            batch, _ = make_batch(batch_size, seq_len, num_classes)
            out = loaded(batch)
            return tuple(out.logits.shape) == (batch_size, num_classes)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DeepGOPlus via 3 constructor paths and compare parity.")
    parser.add_argument("--steps", type=int, default=8, help="Training steps per constructor path")
    parser.add_argument("--batch-size", type=int, default=8, help="Synthetic batch size")
    parser.add_argument("--seq-len", type=int, default=64, help="Synthetic sequence length")
    parser.add_argument("--num-classes", type=int, default=6, help="Number of output classes")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    set_seed(args.seed)
    runs = []

    for name, model in build_models(args.num_classes):
        loss, shape = train_one(
            model,
            steps=args.steps,
            lr=args.lr,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            num_classes=args.num_classes,
        )
        roundtrip_ok = checkpoint_roundtrip_ok(
            model,
            num_classes=args.num_classes,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
        )
        runs.append(
            RunResult(
                name=name,
                init_ok=True,
                final_loss=loss,
                logits_shape=shape,
                checkpoint_roundtrip_ok=roundtrip_ok,
            )
        )

    print("\nDeepGOPlus constructor parity training summary")
    print("=" * 58)
    for r in runs:
        print(
            f"{r.name:20s} | init={r.init_ok} | loss={r.final_loss:.4f} | "
            f"shape={r.logits_shape} | ckpt_roundtrip={r.checkpoint_roundtrip_ok}"
        )

    if not all(r.checkpoint_roundtrip_ok for r in runs):
        raise SystemExit("At least one constructor path failed checkpoint roundtrip.")


if __name__ == "__main__":
    main()
