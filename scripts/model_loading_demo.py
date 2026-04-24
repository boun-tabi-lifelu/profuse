from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from omegaconf import OmegaConf


def _load_config(config_path: str) -> Any:
    path = Path(config_path)
    if path.suffix.lower() == ".json":
        with open(path) as handle:
            return json.load(handle)
    return OmegaConf.load(path)


def _load_overrides(values: list[str]) -> dict[str, Any]:
    if not values:
        return {}
    return OmegaConf.to_container(OmegaConf.from_dotlist(values), resolve=True)


def _merge_config(config: Any, overrides: list[str]) -> Any:
    if not overrides:
        return config
    return OmegaConf.merge(OmegaConf.create(config), OmegaConf.from_dotlist(overrides))


def _artifact_format(config_path: str, weights_path: str) -> str:
    if config_path.endswith(".json") and weights_path.endswith(".safetensors"):
        return "hub"
    if config_path.endswith(".yaml") and weights_path.endswith(".pt"):
        return "base_model"
    return "mixed"


def _model_summary(model, **extra: Any) -> dict[str, Any]:
    return {
        "model_class": model.__class__.__name__,
        "model_module": model.__class__.__module__,
        "parameter_count": sum(param.numel() for param in model.parameters()),
        **extra,
    }


def _convert_artifacts(
    source: str,
    *,
    target_format: str,
    output_dir: str,
    revision: str | None = None,
    cache_dir: str | None = None,
    token: str | None = None,
    local_files_only: bool = False,
    map_location: str = "cpu",
    strict: bool = False,
) -> dict[str, Any]:
    from profuse.models.hub import (
        load_pretrained_model_from_artifacts,
        resolve_pretrained_artifacts,
    )

    config_path, weights_path, label_map_path = resolve_pretrained_artifacts(
        source,
        revision=revision,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        token=token,
    )
    model = load_pretrained_model_from_artifacts(
        config_path=config_path,
        weights_path=weights_path,
        label_map_path=label_map_path,
        map_location=map_location,
        strict=strict,
    )
    source_config = _load_config(config_path)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if target_format == "hub":
        if not hasattr(model, "_save_pretrained"):
            raise TypeError(
                f"{model.__class__.__name__} does not support Hub-style saving."
            )
        model._save_pretrained(str(out_dir))
        output_config = out_dir / "config.json"
        output_weights = out_dir / "pytorch_model.safetensors"
    else:
        model.save(config=source_config, save_dir=str(out_dir))
        output_config = out_dir / "config.yaml"
        output_weights = out_dir / "model.pt"

    return _model_summary(
        model,
        source=source,
        source_format=_artifact_format(config_path, weights_path),
        target_format=target_format,
        output_dir=str(out_dir),
        output_config=str(output_config),
        output_weights=str(output_weights),
    )


def _build_protein_cnn_model():
    from profuse.models.encoders.sequence.cnn import ProteinCNNEncoderConfig
    from profuse.models.prediction_heads.classifier import FunctionHeadConfig
    from profuse.models.sequential.protein_cnn import ProteinCNN, ProteinCNNConfig

    return ProteinCNN.from_config(
        ProteinCNNConfig(
            protein_encoder=ProteinCNNEncoderConfig(nb_filters=32, max_kernel=16, step=8),
            head=FunctionHeadConfig(output_dim=3, hidden_dims=[8], dropout=0.0),
        )
    )


def _build_protein_structure_gnn_model():
    from profuse.models.encoders.structure.gnn import GNNEncoderConfig
    from profuse.models.pooling.base import ReducePoolingConfig
    from profuse.models.prediction_heads.classifier import FunctionHeadConfig
    from profuse.models.structural.protein_structure_gnn import ProteinStructureGNN, ProteinStructureGNNConfig

    return ProteinStructureGNN.from_config(
        ProteinStructureGNNConfig(
            protein_encoder=GNNEncoderConfig(
                model_name="GAT",
                n_hid=[32, 32],
                activations=["elu", "elu"],
                heads=4,
            ),
            pooling=ReducePoolingConfig("sum"),
            head=FunctionHeadConfig(output_dim=3, hidden_dims=[8], dropout=0.0),
        )
    )


def _build_embedding_mlp_model():
    from profuse.models.prediction_heads.classifier import FunctionHeadConfig
    from profuse.models.sequential.emb_mlp import EmbeddingMLP

    return EmbeddingMLP(
        encoder_dim=64,
        source_name="test_src",
        head=FunctionHeadConfig(output_dim=3, hidden_dims=[8], dropout=0.0),
    )


def _build_esm_mlp_model():
    from profuse.models.pooling.base import ReducePoolingConfig
    from profuse.models.prediction_heads.classifier import FunctionHeadConfig
    from profuse.models.sequential.esm_mlp import ESMMLP, ESMMLPConfig
    from profuse.models.encoders.sequence.esm import ESMEncoderConfig

    return ESMMLP.from_config(
        ESMMLPConfig(
            protein_encoder=ESMEncoderConfig(model="ESM-2-8M", finetune=False, layers=None),
            pooling=ReducePoolingConfig("mean"),
            head=FunctionHeadConfig(output_dim=3, hidden_dims=[8], dropout=0.0),
        )
    )


def _build_protein_go_fusion_model():
    from profuse.models.encoders.sequence.esm import ESMEncoderConfig
    from profuse.models.pooling.base import ReducePoolingConfig
    from profuse.models.sequential.protein_go_fusion import (
        ProteinGOFusion,
        ProteinGOFusionConfig,
    )

    label2id = {"GO:0000001": 0, "GO:0000002": 1, "GO:0000003": 2}
    id2label = {value: key for key, value in label2id.items()}
    return ProteinGOFusion.from_config(
        ProteinGOFusionConfig(
            protein_encoder=ESMEncoderConfig(model="ESM-2-8M", finetune=False, layers=None),
            pooling=ReducePoolingConfig("mean"),
            go_encoder={},
            fusion={},
            head={"output_dim": 3, "hidden_dims": [8], "dropout": 0.0},
            label2id=label2id,
            id2label=id2label,
            candidate_go_terms=list(label2id.keys()),
        )
    )


def _build_protein_layer_fusion_model():
    from profuse.models.sequential.protein_layer_fusion import (
        ProteinLayerFusionConfig,
        ProteinLayerFusion,
    )
    from profuse.models.encoders.sequence.esm import ESMEncoderConfig
    from profuse.models.pooling.base import ReducePoolingConfig
    from profuse.models.fusion.mlp_fusion import MLPFusionConfig
    from profuse.models.prediction_heads.classifier import FunctionHeadConfig

    label2id = {"GO:0000001": 0, "GO:0000002": 1, "GO:0000003": 2}
    id2label = {value: key for key, value in label2id.items()}
    return ProteinLayerFusion.from_config(
        ProteinLayerFusionConfig(
            protein_encoder=ESMEncoderConfig(model="ESM-2-8M", layers=[3, 4, 5]),
            pooling=ReducePoolingConfig("mean"),
            fusion=MLPFusionConfig(branch_hidden=[64], post_concat_dim=64, add_residual=False),
            head=FunctionHeadConfig(output_dim=3, hidden_dims=[8], dropout=0.0),
            label2id=label2id,
            id2label=id2label,
        )
    )


def _catalog_entries() -> list[dict[str, Any]]:
    return [
        {
            "model_key": "protein_cnn",
            "builder": _build_protein_cnn_model,
            "requires_online": False,
        },
        {
            "model_key": "protein_structure_gnn",
            "builder": _build_protein_structure_gnn_model,
            "requires_online": False,
        },
        {
            "model_key": "protein_embedding_mlp",
            "builder": _build_embedding_mlp_model,
            "requires_online": False,
        },
        {
            "model_key": "protein_sequence_transformer_mlp",
            "builder": _build_esm_mlp_model,
            "requires_online": True,
            "reason": "requires an ESM backbone download or cached weights",
        },
        {
            "model_key": "protein_go_fusion",
            "builder": _build_protein_go_fusion_model,
            "requires_online": True,
            "reason": "requires ESM and SBERT backbone downloads or cached weights",
        },
        {
            "model_key": "protein_layer_fusion",
            "builder": _build_protein_layer_fusion_model,
            "requires_online": True,
            "reason": "requires an ESM backbone download or cached weights",
        },
        {
            "model_key": "ensemble",
            "builder": None,
            "requires_online": False,
            "reason": "requires member sources and cannot be created standalone",
        },
    ]


def _filter_catalog_entries(
    entries: list[dict[str, Any]],
    selected_models: list[str] | None,
) -> list[dict[str, Any]]:
    if not selected_models:
        return entries
    selected = set(selected_models)
    return [entry for entry in entries if entry["model_key"] in selected]


def cmd_catalog_artifacts(args: argparse.Namespace) -> dict[str, Any]:
    entries = _filter_catalog_entries(_catalog_entries(), args.models)
    output_root = Path(args.output_root)

    planned: list[dict[str, Any]] = []
    created: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []

    for entry in entries:
        model_key = entry["model_key"]
        if entry["builder"] is None:
            skipped.append(
                {
                    "model_key": model_key,
                    "reason": entry["reason"],
                }
            )
            continue
        if entry["requires_online"] and not args.include_online:
            skipped.append(
                {
                    "model_key": model_key,
                    "reason": entry["reason"],
                }
            )
            continue

        model_root = output_root / model_key
        native_base_dir = model_root / "native" / "base_model"
        native_hub_dir = model_root / "native" / "hub"
        converted_hub_dir = model_root / "converted" / "from_base_model_to_hub"
        converted_base_dir = model_root / "converted" / "from_hub_to_base_model"

        plan = {
            "model_key": model_key,
            "native_base_dir": str(native_base_dir),
            "native_hub_dir": str(native_hub_dir),
            "converted_hub_dir": str(converted_hub_dir),
            "converted_base_dir": str(converted_base_dir),
        }
        planned.append(plan)

        if args.dry_run:
            continue

        try:
            builder: Callable[[], Any] = entry["builder"]
            model = builder()
            source_config = model.to_config_dict()

            model.save(config=source_config, save_dir=str(native_base_dir))
            model._save_pretrained(str(native_hub_dir))

            base_to_hub = _convert_artifacts(
                str(native_base_dir),
                target_format="hub",
                output_dir=str(converted_hub_dir),
                map_location=args.map_location,
                strict=args.strict,
            )
            hub_to_base = _convert_artifacts(
                str(native_hub_dir),
                target_format="base_model",
                output_dir=str(converted_base_dir),
                map_location=args.map_location,
                strict=args.strict,
            )
            created.append(
                {
                    **plan,
                    "native_model_class": model.__class__.__name__,
                    "parameter_count": sum(param.numel() for param in model.parameters()),
                    "base_to_hub": base_to_hub["target_format"],
                    "hub_to_base": hub_to_base["target_format"],
                }
            )
        except Exception as exc:
            failed.append(
                {
                    "model_key": model_key,
                    "error": str(exc),
                }
            )
            if args.fail_fast:
                raise

    return {
        "command": "catalog-artifacts",
        "output_root": str(output_root),
        "dry_run": args.dry_run,
        "planned": planned,
        "created": created,
        "skipped": skipped,
        "failed": failed,
    }


def cmd_create(args: argparse.Namespace) -> dict[str, Any]:
    from profuse.models.base_model import BaseModel

    config = _load_config(args.config) if args.config else None
    overrides = _load_overrides(args.set_values)

    if config is not None:
        config = _merge_config(config, args.set_values)
        if args.model:
            model = BaseModel.create(model=args.model, config=config)
        else:
            model = BaseModel.create(config=config)
        return _model_summary(
            model,
            command="create",
            model_spec=args.model,
            config_path=args.config,
        )

    if not args.model:
        raise ValueError("create requires either --model or --config.")

    model = BaseModel.create(model=args.model, init_kwargs=overrides or None)
    return _model_summary(
        model,
        command="create",
        model_spec=args.model,
        config_path=None,
    )


def cmd_load_pretrained(args: argparse.Namespace) -> dict[str, Any]:
    from profuse.models.hub import (
        load_pretrained_model_from_artifacts,
        resolve_pretrained_artifacts,
    )

    config_path, weights_path, label_map_path = resolve_pretrained_artifacts(
        args.source,
        revision=args.revision,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
        token=args.token,
    )
    model = load_pretrained_model_from_artifacts(
        config_path=config_path,
        weights_path=weights_path,
        label_map_path=label_map_path,
        map_location=args.map_location,
        strict=args.strict,
    )
    return _model_summary(
        model,
        command="load-pretrained",
        source=args.source,
        artifact_format=_artifact_format(config_path, weights_path),
        config_path=config_path,
        weights_path=weights_path,
        has_label_map=label_map_path is not None,
    )


def cmd_convert_artifacts(args: argparse.Namespace) -> dict[str, Any]:
    payload = _convert_artifacts(
        args.source,
        target_format=args.target_format,
        output_dir=args.output_dir,
        revision=args.revision,
        cache_dir=args.cache_dir,
        token=args.token,
        local_files_only=args.local_files_only,
        map_location=args.map_location,
        strict=args.strict,
    )
    return {
        "command": "convert-artifacts",
        **payload,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Demonstrate unified ProFuSE model creation and pretrained loading."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    create_parser = subparsers.add_parser(
        "create",
        help="Instantiate a model through BaseModel.create().",
    )
    create_parser.add_argument(
        "--model",
        help="Registered model key or dotted class path.",
    )
    create_parser.add_argument(
        "--config",
        help="Path to a YAML or JSON model config.",
    )
    create_parser.add_argument(
        "--set",
        dest="set_values",
        action="append",
        default=[],
        help="OmegaConf-style override, for example 'head.hidden_dims=[8]'.",
    )
    create_parser.set_defaults(handler=cmd_create)

    load_parser = subparsers.add_parser(
        "load-pretrained",
        help="Load a local directory or HF repo through the shared pretrained loader.",
    )
    load_parser.add_argument("--source", required=True, help="Local path or HF repo id.")
    load_parser.add_argument("--revision")
    load_parser.add_argument("--cache-dir")
    load_parser.add_argument("--token")
    load_parser.add_argument("--map-location", default="cpu")
    load_parser.add_argument("--local-files-only", action="store_true")
    load_parser.add_argument("--strict", action="store_true")
    load_parser.set_defaults(handler=cmd_load_pretrained)

    convert_parser = subparsers.add_parser(
        "convert-artifacts",
        help="Convert between Hub-style and BaseModel-style saved model layouts.",
    )
    convert_parser.add_argument("--source", required=True, help="Local path or HF repo id.")
    convert_parser.add_argument(
        "--target-format",
        choices=("hub", "base_model"),
        required=True,
        help="Artifact layout to write to --output-dir.",
    )
    convert_parser.add_argument("--output-dir", required=True)
    convert_parser.add_argument("--revision")
    convert_parser.add_argument("--cache-dir")
    convert_parser.add_argument("--token")
    convert_parser.add_argument("--map-location", default="cpu")
    convert_parser.add_argument("--local-files-only", action="store_true")
    convert_parser.add_argument("--strict", action="store_true")
    convert_parser.set_defaults(handler=cmd_convert_artifacts)

    catalog_parser = subparsers.add_parser(
        "catalog-artifacts",
        help="Create native and converted artifacts for the offline-safe model catalog.",
    )
    catalog_parser.add_argument("--output-root", required=True)
    catalog_parser.add_argument(
        "--models",
        nargs="*",
        help="Optional subset of model keys to generate.",
    )
    catalog_parser.add_argument(
        "--include-online",
        action="store_true",
        help="Attempt models that need downloaded/cached backbones.",
    )
    catalog_parser.add_argument("--map-location", default="cpu")
    catalog_parser.add_argument("--strict", action="store_true")
    catalog_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the planned catalog actions without building models.",
    )
    catalog_parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop on the first creation/conversion failure.",
    )
    catalog_parser.set_defaults(handler=cmd_catalog_artifacts)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    payload = args.handler(args)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
