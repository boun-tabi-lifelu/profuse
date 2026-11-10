#!/usr/bin/env python3
"""Summarize the contents of a PyTorch checkpoint.

This utility prints:
- top-level keys with subtree tensor counts and total tensor bytes
- flattened tensor leaves sorted by size

Example:
    python3 experiments/scripts/summarize_torch_checkpoint.py \
        models/<dataset>/<ASPECT>/<exp_name>/checkpoints/best_model.ckpt
"""

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


from omegaconf import OmegaConf



DEFAULT_CKPT = Path("profuse/tmp/best_model.ckpt")


@dataclass
class TensorLeaf:
    key: str
    shape: tuple[int, ...]
    dtype: str
    numel: int
    bytes: int


@dataclass
class LeafGroup:
    name: str
    leaves: list[TensorLeaf]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize keys and tensor sizes in a PyTorch checkpoint.")
    parser.add_argument(
        "checkpoint",
        nargs="?",
        default=str(DEFAULT_CKPT),
        help=f"Path to checkpoint file (default: {DEFAULT_CKPT})",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=50,
        help="Number of largest tensor leaves to print (default: 50).",
    )
    parser.add_argument(
        "--load-mode",
        choices=("auto", "safe", "full"),
        default="auto",
        help=(
            "Checkpoint load strategy. 'safe' uses weights_only=True, "
            "'full' uses weights_only=False, 'auto' tries safe first then full."
        ),
    )
    parser.add_argument(
        "--include-overall-largest",
        action="store_true",
        help="Also print the overall largest tensor leaves across the whole checkpoint.",
    )
    return parser.parse_args()


def _join_key(prefix: str, key: str) -> str:
    return f"{prefix}.{key}" if prefix else key


def normalize_container(obj: Any) -> Any:
    if OmegaConf is None:
        return obj

 
    if OmegaConf.is_config(obj):
        return OmegaConf.to_container(obj, resolve=False, enum_to_str=True)

    return obj


def collect_tensor_leaves(obj: Any, prefix: str = "") -> list[TensorLeaf]:
    obj = normalize_container(obj)
    leaves: list[TensorLeaf] = []

    if obj is None:
        return leaves

    if isinstance(obj, torch.Tensor):
        leaves.append(
            TensorLeaf(
                key=prefix or "<root>",
                shape=tuple(int(dim) for dim in obj.shape),
                dtype=str(obj.dtype),
                numel=int(obj.numel()),
                bytes=int(obj.numel() * obj.element_size()),
            )
        )
        return leaves

    if isinstance(obj, Mapping):
        for key, value in obj.items():
            leaves.extend(collect_tensor_leaves(value, _join_key(prefix, str(key))))
        return leaves

    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray)):
        for idx, value in enumerate(obj):
            item_key = f"{prefix}[{idx}]" if prefix else f"[{idx}]"
            leaves.extend(collect_tensor_leaves(value, item_key))
        return leaves

    return leaves


def describe_value(value: Any) -> str:
    value = normalize_container(value)

    if value is None:
        return "skipped"
    if isinstance(value, torch.Tensor):
        return f"tensor shape={tuple(value.shape)} dtype={value.dtype}"
    if isinstance(value, Mapping):
        return f"dict[{len(value)}]"
    if isinstance(value, tuple):
        return f"tuple[{len(value)}]"
    if isinstance(value, list):
        return f"list[{len(value)}]"
    if isinstance(value, str):
        return f"str[{len(value)}]"
    return type(value).__name__


def human_bytes(size: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    value = float(size)
    for unit in units:
        if value < 1024.0 or unit == units[-1]:
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{size} B"


def print_top_level_summary(checkpoint: Any) -> None:
    if not isinstance(checkpoint, Mapping):
        print(f"Root object is {type(checkpoint).__name__}, not a dict-like checkpoint.")
        return

    print("Top-level keys")
    print("--------------")
    for key, value in checkpoint.items():
        leaves = collect_tensor_leaves(value, str(key))
        total_bytes = sum(leaf.bytes for leaf in leaves)
        print(
            f"{key}: {describe_value(value)} | tensors={len(leaves)} | "
            f"tensor_bytes={total_bytes} ({human_bytes(total_bytes)})"
        )


def print_largest_tensors(leaves: list[TensorLeaf], top_k: int) -> None:
    print()
    print(f"Largest tensor leaves (top {min(top_k, len(leaves))})")
    print("--------------------------------")
    for leaf in sorted(leaves, key=lambda item: item.bytes, reverse=True)[:top_k]:
        print(
            f"{leaf.key}: shape={leaf.shape} dtype={leaf.dtype} "
            f"numel={leaf.numel} bytes={leaf.bytes} ({human_bytes(leaf.bytes)})"
        )


def filter_leaves_by_prefix(leaves: list[TensorLeaf], prefix: str) -> list[TensorLeaf]:
    prefix_dot = prefix + "."
    return [leaf for leaf in leaves if leaf.key == prefix or leaf.key.startswith(prefix_dot)]


def summarize_leaves(label: str, leaves: list[TensorLeaf]) -> None:
    total_bytes = sum(leaf.bytes for leaf in leaves)
    total_numel = sum(leaf.numel for leaf in leaves)
    print(f"{label}: tensors={len(leaves)} numel={total_numel} bytes={total_bytes} ({human_bytes(total_bytes)})")


def _key_after_prefix(key: str, prefix: str) -> str:
    if key == prefix:
        return ""
    if key.startswith(prefix + "."):
        return key[len(prefix) + 1 :]
    return key


def aggregate_state_dict_modules(leaves: list[TensorLeaf], prefix: str = "state_dict") -> list[tuple[str, int, int]]:
    buckets: dict[str, dict[str, int]] = defaultdict(lambda: {"tensors": 0, "bytes": 0})
    for leaf in filter_leaves_by_prefix(leaves, prefix):
        suffix = _key_after_prefix(leaf.key, prefix)
        parts = suffix.split(".")
        group = ".".join(parts[:3]) if len(parts) >= 3 else suffix
        if not group:
            group = "<root>"
        buckets[group]["tensors"] += 1
        buckets[group]["bytes"] += leaf.bytes

    rows = [(name, stats["tensors"], stats["bytes"]) for name, stats in buckets.items()]
    rows.sort(key=lambda item: item[2], reverse=True)
    return rows


def aggregate_optimizer_slots(leaves: list[TensorLeaf], prefix: str = "optimizer_states") -> list[tuple[str, int, int]]:
    buckets: dict[str, dict[str, int]] = defaultdict(lambda: {"tensors": 0, "bytes": 0})
    for leaf in filter_leaves_by_prefix(leaves, prefix):
        if ".state." in leaf.key:
            slot_name = leaf.key.rsplit(".", 1)[-1]
        else:
            slot_name = _key_after_prefix(leaf.key, prefix).split(".", 1)[0] or "<root>"
        buckets[slot_name]["tensors"] += 1
        buckets[slot_name]["bytes"] += leaf.bytes

    rows = [(name, stats["tensors"], stats["bytes"]) for name, stats in buckets.items()]
    rows.sort(key=lambda item: item[2], reverse=True)
    return rows


def print_aggregate_rows(title: str, rows: list[tuple[str, int, int]], top_k: int) -> None:
    print()
    print(title)
    print("-" * len(title))
    if not rows:
        print("None")
        return

    for name, tensors, total_bytes in rows[:top_k]:
        print(f"{name}: tensors={tensors} bytes={total_bytes} ({human_bytes(total_bytes)})")


def print_group_summary(group: LeafGroup, top_k: int, aggregate_title: str, aggregate_rows: list[tuple[str, int, int]]) -> None:
    print()
    print(group.name)
    print("=" * len(group.name))
    summarize_leaves("Total", group.leaves)
    print_aggregate_rows(aggregate_title, aggregate_rows, top_k)
    print()
    print(f"Largest {group.name.lower()} tensors (top {min(top_k, len(group.leaves))})")
    print("-" * (29 + len(str(min(top_k, len(group.leaves))))))
    if not group.leaves:
        print("None")
        return
    for leaf in sorted(group.leaves, key=lambda item: item.bytes, reverse=True)[:top_k]:
        print(
            f"{leaf.key}: shape={leaf.shape} dtype={leaf.dtype} "
            f"numel={leaf.numel} bytes={leaf.bytes} ({human_bytes(leaf.bytes)})"
        )


def load_checkpoint(ckpt_path: Path, load_mode: str) -> tuple[Any, str]:
    errors: list[str] = []

    if load_mode in {"auto", "safe"}:
        try:
            return torch.load(ckpt_path, map_location="cpu", weights_only=True), "safe"
        except Exception as exc:  # pragma: no cover - depends on checkpoint format
            errors.append(f"safe load failed: {exc}")
            if load_mode == "safe":
                raise

    if load_mode in {"auto", "full"}:
        try:
            return torch.load(ckpt_path, map_location="cpu", weights_only=False), "full"
        except ModuleNotFoundError as exc:  # pragma: no cover - env dependent
            missing = exc.name or "unknown module"
            details = "; ".join(errors)
            raise RuntimeError(
                f"Full checkpoint load requires module '{missing}'. "
                f"Run this script inside the training environment or install the missing dependency. "
                f"Previous attempts: {details}"
            ) from exc
        except Exception as exc:  # pragma: no cover - depends on checkpoint format
            errors.append(f"full load failed: {exc}")
            if load_mode == "full":
                raise

    raise RuntimeError("Could not load checkpoint. " + "; ".join(errors))


def main() -> int:
    args = parse_args()
    ckpt_path = Path(args.checkpoint).expanduser().resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    checkpoint, load_mode_used = load_checkpoint(ckpt_path, args.load_mode)
    leaves = collect_tensor_leaves(checkpoint)
    total_tensor_bytes = sum(leaf.bytes for leaf in leaves)

    print(f"Checkpoint: {ckpt_path}")
    print(f"Load mode used: {load_mode_used}")
    print(f"Tensor leaves: {len(leaves)}")
    print(f"Total tensor bytes: {total_tensor_bytes} ({human_bytes(total_tensor_bytes)})")
    print()

    print_top_level_summary(checkpoint)

    model_group = LeafGroup(name="Model summary", leaves=filter_leaves_by_prefix(leaves, "state_dict"))
    optimizer_group = LeafGroup(name="Optimizer summary", leaves=filter_leaves_by_prefix(leaves, "optimizer_states"))

    if model_group.leaves:
        print_group_summary(
            model_group,
            top_k=args.top_k,
            aggregate_title="Largest model modules by total tensor bytes",
            aggregate_rows=aggregate_state_dict_modules(leaves),
        )

    if optimizer_group.leaves:
        print_group_summary(
            optimizer_group,
            top_k=args.top_k,
            aggregate_title="Optimizer slots by total tensor bytes",
            aggregate_rows=aggregate_optimizer_slots(leaves),
        )

    other_leaves = [
        leaf
        for leaf in leaves
        if not leaf.key.startswith("state_dict.") and not leaf.key.startswith("optimizer_states.")
    ]
    if other_leaves:
        print()
        print("Other tensor leaves")
        print("==================")
        summarize_leaves("Total", other_leaves)

    if args.include_overall_largest:
        print_largest_tensors(leaves, args.top_k)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
