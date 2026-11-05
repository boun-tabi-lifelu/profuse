import copy
import logging
import json
import importlib
from collections.abc import Mapping
from pathlib import Path
from typing import List, Tuple, Dict, Any

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate, to_absolute_path
from omegaconf import DictConfig, ListConfig, OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm
import pandas as pd

from profuse.data.dataset import ProteinDataset, ProteinRecord
from profuse.data.modules.datamodule import ProteinDataModule
from profuse.models.base_model import BaseModel
from profuse.models.hub import (
    MODEL_REGISTRY,
    ensure_model_registered,
    extract_model_key,
    has_custom_pretrained_loader,
    load_model_config,
    load_pretrained_model,
    resolve_pretrained_config_path,
)

from profuse.data.modules.base_dataset import SequenceDataset  # adjust path if needed
from profuse.label_space import (
    ensure_label_space_match,
    id2label_to_label2id,
    normalize_label2id,
    write_prediction_label_map,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


DATASET_PATH_KEYS = (
    "source",
    "go_obo_path",
    "label_map_path",
    "structure_raw_dir",
    "structure_processed_dir",
)

MODEL_PATH_KEYS = (
    "path",
    "cache_dir",
    "local_dir",
    "manifest_path",
    "hf_cache_dir",
    "label2id",
    "id2label",
    "term2id",
)

CONFIG_PATH_KEYS = set(DATASET_PATH_KEYS) | set(MODEL_PATH_KEYS)

def _load_model_from_hf(cfg: DictConfig, *, map_location: str):
    inference_cfg = cfg.inference
    repo_id = inference_cfg.get("hf_repo_id", None)
    if not repo_id:
        raise ValueError("inference.model_source='hf' requires inference.hf_repo_id.")

    revision = inference_cfg.get("hf_revision", None)
    cache_dir = inference_cfg.get("hf_cache_dir", None)
    token = inference_cfg.get("hf_token", None)
    local_files_only = bool(inference_cfg.get("hf_local_files_only", False))
    strict = bool(inference_cfg.get("strict", False))

    config_path = resolve_pretrained_config_path(
        repo_id,
        revision=revision,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        token=token,
    )
    config = load_model_config(config_path)
    model_key = extract_model_key(config)

    if model_key:
        ensure_model_registered(model_key)
        model_cls = MODEL_REGISTRY[model_key]
        if has_custom_pretrained_loader(model_cls):
            logger.info(
                "Loading model from HF Hub repo '%s' via custom model loader '%s'",
                repo_id,
                model_key,
            )
            return model_cls.from_pretrained(
                repo_id,
                revision=revision,
                cache_dir=cache_dir,
                token=token,
                local_files_only=local_files_only,
                map_location=map_location,
                strict=strict,
            )

    logger.info("Loading model from HF Hub repo '%s' via generic loader", repo_id)
    return load_pretrained_model(
        repo_id,
        revision=revision,
        cache_dir=cache_dir,
        token=token,
        local_files_only=local_files_only,
        map_location=map_location,
        strict=strict,
    )


def _extract_id_to_go_from_model(model) -> Dict[int, str] | None:
    model_id2label = getattr(model, "id2label", None)
    if isinstance(model_id2label, Mapping) and model_id2label:
        return {int(k): str(v) for k, v in model_id2label.items()}

    model_label2id = getattr(model, "label2id", None)
    if isinstance(model_label2id, Mapping) and model_label2id:
        return {int(v): str(k) for k, v in model_label2id.items()}

    return None


def _resolve_runtime_device(device: str, map_location: str) -> tuple[str, str]:
    resolved_device = device
    resolved_map_location = map_location

    if device == "auto":
        resolved_device = "cuda" if torch.cuda.is_available() else "cpu"

    if map_location == "auto":
        resolved_map_location = "cuda:0" if torch.cuda.is_available() else "cpu"

    return resolved_device, resolved_map_location


def _resolve_local_path(path_value: str | Path | None) -> Path | None:
    if path_value is None:
        return None

    path_str = str(path_value).strip()
    if not path_str:
        return None

    expanded_path = Path(path_str).expanduser()
    if expanded_path.is_absolute():
        return expanded_path

    return Path(to_absolute_path(str(expanded_path)))


def _resolve_cfg_paths(cfg: Any) -> Any:
    if cfg is None:
        return None

    def _resolve_value(key: str | None, value: Any) -> Any:
        if isinstance(value, dict):
            return {child_key: _resolve_value(child_key, child_value) for child_key, child_value in value.items()}

        if isinstance(value, list):
            return [_resolve_value(None, item) for item in value]

        if key in CONFIG_PATH_KEYS and isinstance(value, (str, Path)):
            resolved_value = _resolve_local_path(value)
            if resolved_value is not None:
                return str(resolved_value)

        return value

    container = OmegaConf.to_container(cfg, resolve=True) if isinstance(cfg, (DictConfig, ListConfig)) else cfg
    resolved_container = _resolve_value(None, container)

    if isinstance(cfg, DictConfig):
        return OmegaConf.create(resolved_container)
    if isinstance(cfg, ListConfig):
        return OmegaConf.create(resolved_container)
    return resolved_container


def _load_mapping_config(mapping_value: Any) -> Dict[str, Any] | None:
    if mapping_value is None:
        return None

    raw_value = OmegaConf.to_container(mapping_value, resolve=True) if isinstance(mapping_value, (DictConfig, ListConfig)) else mapping_value
    if isinstance(raw_value, str):
        mapping_path = _resolve_local_path(raw_value)
        if mapping_path is None or not mapping_path.is_file():
            raise FileNotFoundError(f"Label mapping file not found at {mapping_path}")
        with open(mapping_path) as f:
            raw_value = json.load(f)

    if raw_value is None:
        return None
    if not isinstance(raw_value, dict):
        raise TypeError(f"Expected label mapping to be a dict or JSON path, got {type(raw_value)}")

    return raw_value


def _realign_dataset_label_space_to_model(
    *,
    model_label2id: Dict[str, int],
    dataset_manager,
    dataset_split: str,
) -> bool:
    dataset_label2id = getattr(dataset_manager, "go_terms_to_ids", None)
    if not isinstance(dataset_label2id, dict) or not dataset_label2id:
        return False

    normalized_model = normalize_label2id(model_label2id)
    normalized_dataset = normalize_label2id(dataset_label2id)

    if normalized_model == normalized_dataset:
        return False

    if set(normalized_model) != set(normalized_dataset):
        return False

    dataset = getattr(dataset_manager, "dataset", None)
    if dataset is None or not hasattr(dataset, "transform_labels"):
        raise ValueError(
            "Inference dataset label space uses the same GO terms as the model checkpoint "
            "but a different index order, and the dataset cannot be realigned because "
            "dataset.transform_labels is unavailable."
        )

    logger.warning(
        "Inference dataset label space (%s) has the same GO terms as the model checkpoint "
        "but a different index order; realigning to model.id2label/label2id ordering.",
        dataset_split,
    )
    dataset_manager.go_terms_to_ids = dict(normalized_model)
    dataset_manager.num_classes = len(normalized_model)
    dataset.transform_labels(dataset_manager.go_terms_to_ids, multi_hot=True)
    return True


@hydra.main(config_path="conf", config_name="inference", version_base="1.1")
def main(cfg: DictConfig) -> None:
    """
    Inference script that can use either:

      - source: "fasta"
        -> load query sequences from a FASTA file with ProteinDataset.load_sequences
      - source: "dataset"
        -> use a dataset via ProteinDataModule:
             * if cfg.inference.dataset is provided, use that
             * otherwise, fall back to the dataset config from the training run
             * cfg.inference.split chooses the dataset split ("val" or "test")

    Expected conf/infer.yaml example:

        inference:
          model_dir: runs/profuse_cafa5_MFO/2025-11-20_12-00-00
          model_filename: model.pt        # or Lightning ckpt name
          map_location: cuda:0
          source: fasta                   # "fasta" or "dataset"
          fasta_path: data/queries.fasta  # used only if source="fasta"
          split: test                     # used only if source="dataset"
          batch_size: 16
          num_workers: 4
          device: cuda
          threshold: 0.0
          output_csv: predictions.csv

          # OPTIONAL: override dataset used at inference:
          # dataset:
          #   _target_: profuse.data.modules.datamodule.ProteinDataModule
          #   ... your dataset kwargs ...
    """
    model_source = cfg.inference.get("model_source", "local")
    if model_source not in {"local", "hf"}:
        raise ValueError(f"Unknown inference.model_source='{model_source}'. Use 'local' or 'hf'.")

    run_dir = _resolve_local_path(cfg.inference.get("model_dir", None)) if model_source == "local" else None
    model_filename = cfg.inference.get("model_filename", "model.pt")
    map_location = cfg.inference.get("map_location", "cpu")
    source = cfg.inference.get("source", "fasta")
    dataset_split = str(cfg.inference.get("split", "test")).lower()
    fasta_path = _resolve_local_path(cfg.inference.get("fasta_path", None)) if source == "fasta" else None
    batch_size = int(cfg.inference.get("batch_size", 16))
    num_workers = int(cfg.inference.get("num_workers", 4))
    device = cfg.inference.get("device", "cpu")
    threshold = float(cfg.inference.get("threshold", 0.0))
    output_csv = cfg.inference.get("output_csv", "predictions.csv")
    enforce_label_space_match = bool(cfg.inference.get("enforce_label_space_match", True))
    device, map_location = _resolve_runtime_device(device, map_location)

    hydra_run_dir = _resolve_local_path(HydraConfig.get().run.dir)
    if hydra_run_dir is None:
        raise RuntimeError("Hydra run directory is unavailable.")
    logger.info("Hydra run dir: %s", hydra_run_dir)
    if model_source == "local":
        if run_dir is None:
            raise ValueError("inference.model_dir is required when inference.model_source='local'.")
        logger.info("Loading trained local run from: %s", run_dir)
    else:
        logger.info("Loading trained model from HF Hub repository.")

    # ------------------------------------------------------------------ #
    # Load training config (for GO mapping; dataset only as fallback)
    # ------------------------------------------------------------------ #
    if model_source == "local":
        assert run_dir is not None
        config_path = BaseModel.resolve_config_path(str(run_dir), model_filename)
        logger.info("Using training config from: %s", config_path)
        train_cfg = OmegaConf.load(config_path)
        resolved_train_model_cfg = (
            _resolve_cfg_paths(train_cfg.model)
            if isinstance(train_cfg, DictConfig) and "model" in train_cfg
            else None
        )
        # Dataset config from training run (fallback)
        if isinstance(train_cfg, DictConfig) and "dataset" in train_cfg:
            train_dataset_cfg = train_cfg.dataset
        else:
            train_dataset_cfg = None
    else:
        train_cfg = None
        resolved_train_model_cfg = None
        train_dataset_cfg = None

    # Inference-time dataset override (highest priority)
    inference_dataset_cfg = cfg.inference.get("dataset", None)

    if inference_dataset_cfg is not None:
        dataset_cfg = inference_dataset_cfg
        logger.info("Using dataset configuration from cfg.inference.dataset for inference.")
        # A loader-side featuriser belongs to the model (featurize_in_dataloader runs),
        # so keep it when only the data source is overridden.
        train_featuriser = (
            train_dataset_cfg.get("input_featuriser", None) if train_dataset_cfg is not None else None
        )
        if train_featuriser is not None and dataset_cfg.get("input_featuriser", None) is None:
            dataset_cfg = copy.deepcopy(dataset_cfg)
            OmegaConf.update(dataset_cfg, "input_featuriser", train_featuriser, force_add=True)
            OmegaConf.update(dataset_cfg, "featurize_in_dataloader", True, force_add=True)
    else:
        dataset_cfg = train_dataset_cfg
        if dataset_cfg is not None:
            logger.info("Using dataset configuration from training config for inference.")
        else:
            if model_source == "local":
                logger.warning(
                    "No dataset configuration found in either cfg.inference.dataset "
                    "or training config. 'dataset' source will not be available."
                )
            else:
                logger.info(
                    "No cfg.inference.dataset override provided. "
                    "HF model inference will support only source='fasta'."
                )

    dataset_cfg = _resolve_cfg_paths(dataset_cfg)

    if source == "dataset":
        if dataset_split not in {"val", "test"}:
            raise ValueError(
                f"Unknown inference.split='{dataset_split}', expected 'val' or 'test'."
            )

        if dataset_cfg is not None:
            if not isinstance(dataset_cfg, DictConfig):
                dataset_cfg = OmegaConf.create(dataset_cfg)
            else:
                dataset_cfg = copy.deepcopy(dataset_cfg)

            OmegaConf.update(dataset_cfg, "batch_size", batch_size, force_add=True)
            OmegaConf.update(dataset_cfg, "num_workers", num_workers, force_add=True)
            OmegaConf.update(dataset_cfg, "device", device, force_add=True)

    # ------------------------------------------------------------------ #
    # Load GO mapping from training config (model.id2label / model.label2id)
    # ------------------------------------------------------------------ #
    id_to_go: Dict[int, str] | None = None

    if resolved_train_model_cfg is not None:
        model_cfg = resolved_train_model_cfg

        # Prefer explicit id2label if present
        if "id2label" in model_cfg and model_cfg.id2label is not None:
            raw = _load_mapping_config(model_cfg.id2label)
            # keys might be str; ensure int
            if raw is not None:
                id_to_go = {int(k): str(v) for k, v in raw.items()}
                logger.info("Recovered %d GO terms from model.id2label.", len(id_to_go))

        # Otherwise build from label2id if available
        elif "label2id" in model_cfg and model_cfg.label2id is not None:
            raw = _load_mapping_config(model_cfg.label2id)
            # raw: {go_term: id}; invert
            if raw is not None:
                id_to_go = {int(v): str(k) for k, v in raw.items()}
                logger.info(
                    "Recovered %d GO terms from model.label2id (inverted to id2label).",
                    len(id_to_go),
                )
        else:
            logger.warning(
                "No model.id2label or model.label2id found in training config. "
                "Predictions will be exported with label index only."
            )
    else:
        logger.warning(
            "No top-level 'model' found in training config. "
            "Predictions will be exported with label index only."
        )

    if id_to_go is None and model_source == "local" and run_dir is not None:
        sidecar_label2id_path = Path(run_dir) / "go_terms_to_ids.json"
        if not sidecar_label2id_path.exists() and Path(run_dir).name == "checkpoints":
            # train.py writes the label map to the run directory, one level above.
            sidecar_label2id_path = Path(run_dir).parent / "go_terms_to_ids.json"
        if sidecar_label2id_path.exists():
            with sidecar_label2id_path.open("r", encoding="utf-8") as handle:
                sidecar_label2id = normalize_label2id(json.load(handle))
            id_to_go = {int(idx): str(term) for term, idx in sidecar_label2id.items()}
            logger.info(
                "Recovered %d GO terms from local run label map %s.",
                len(id_to_go),
                sidecar_label2id_path,
            )

    # ------------------------------------------------------------------ #
    # Load model
    # ------------------------------------------------------------------ #
    if model_source == "local":
        assert run_dir is not None
        logger.info("Loading trained model from local run dir %s", run_dir)
        model: BaseModel = BaseModel.load_from_dir(
            load_dir=str(run_dir),
            filename=model_filename,
            map_location=map_location,
            strict=bool(cfg.inference.get("strict", True)),
            config_override=resolved_train_model_cfg,
        )
    else:
        model = _load_model_from_hf(cfg, map_location=map_location)

    if id_to_go is None:
        id_to_go = _extract_id_to_go_from_model(model)
        if id_to_go:
            logger.info("Recovered %d GO terms from loaded model metadata.", len(id_to_go))
    model_label2id = id2label_to_label2id(id_to_go) if id_to_go is not None else None
    if not cfg.inference.get("apply_hierarchy_constraint", True) and getattr(model, "hierarchy_constraint", None) is not None:
        logger.info("Dropping the model's hierarchy constraint (%s): scoring raw outputs.",
                    model.hierarchy_constraint.__class__.__name__)
        model.hierarchy_constraint = None
    model.to(device)
    model.eval()
    logger.info("Model loaded and moved to %s", device)

    # ------------------------------------------------------------------ #
    # Build dataloader from inference source
    # ------------------------------------------------------------------ #
    if source == "dataset":
        if dataset_cfg is None:
            raise ValueError(
                "inference.source='dataset' requires either:\n"
                "  - cfg.inference.dataset to be set, or\n"
                "  - a top-level 'dataset' section in the training config."
            )

        logger.info("Using dataset %s split for inference.", dataset_split)
        # Convert config to plain kwargs so instantiated objects can be passed
        # without storing them back into an OmegaConf node.
        dataset_kwargs = (
            OmegaConf.to_container(dataset_cfg, resolve=True)
            if isinstance(dataset_cfg, (DictConfig, ListConfig))
            else copy.deepcopy(dataset_cfg)
        )
        input_featuriser_cfg = dataset_kwargs.get("input_featuriser", None)
        if input_featuriser_cfg is not None and not callable(input_featuriser_cfg):
            dataset_kwargs["input_featuriser"] = instantiate(input_featuriser_cfg)
        dm = ProteinDataModule(**dataset_kwargs)
        dm.setup(stage=dataset_split)

        if model_label2id is not None:
            _realign_dataset_label_space_to_model(
                model_label2id=model_label2id,
                dataset_manager=dm.mgr,
                dataset_split=dataset_split,
            )
            try:
                ensure_label_space_match(
                    expected_label2id=model_label2id,
                    actual_label2id=dm.mgr.go_terms_to_ids,
                    expected_name="model checkpoint label space",
                    actual_name=f"inference dataset label space ({dataset_split})",
                )
            except ValueError as exc:
                if enforce_label_space_match:
                    raise ValueError(
                        "Inference aborted because the model checkpoint label space does not "
                        "match the dataset label space. If this is intentional, set "
                        f"inference.enforce_label_space_match=false. Details: {exc}"
                    ) from exc
                logger.warning("Ignoring label-space mismatch: %s", exc)
                # Predict in the model's own label space: binding the dataset's map would hand
                # GO-query models (ProteinGOFusion) the dataset's terms as their queries.
                dm.mgr.go_terms_to_ids = dict(normalize_label2id(model_label2id))
                dm.mgr.num_classes = len(dm.mgr.go_terms_to_ids)
                if hasattr(dm.mgr.dataset, "transform_labels"):
                    dm.mgr.dataset.transform_labels(dm.mgr.go_terms_to_ids, multi_hot=True)

        if hasattr(model, "bind_dataset"):
            model.bind_dataset(dm.mgr)
            if model_label2id is None:
                id_to_go = _extract_id_to_go_from_model(model)
                model_label2id = id2label_to_label2id(id_to_go) if id_to_go is not None else None

        if dataset_split == "val":
            if hasattr(dm, "val_dataloader"):
                loader = dm.val_dataloader()
            else:
                loader = None
        else:
            if hasattr(dm, "test_dataloader"):
                loader = dm.test_dataloader()
            else:
                loader = dm.get_test_loader()

        if loader is None:
            raise RuntimeError(
                f"No {dataset_split} dataloader available from ProteinDataModule."
            )

    elif source == "fasta":
        if fasta_path is None or not fasta_path.is_file():
            raise FileNotFoundError(
                f"inference.source='fasta' but fasta_path is invalid: {fasta_path}"
            )
        logger.info("Using FASTA queries from: %s", fasta_path)

        proto_ds: ProteinDataset = ProteinDataset.load_sequences(str(fasta_path))
        records: List[ProteinRecord] = list(proto_ds.records.values())
        logger.info("Loaded %d query proteins from FASTA.", len(records))

        seq_ds = SequenceDataset(records=records, device=device, external_sequences=None)
        loader = DataLoader(
            seq_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=seq_ds.collate_fn,
        )
    else:
        raise ValueError(f"Unknown inference.source='{source}', expected 'fasta' or 'dataset'.")

    logger.info("Inference source='%s', number of batches ~ %d", source, len(loader))

    # ------------------------------------------------------------------ #
    # Run predictions
    # ------------------------------------------------------------------ #
    logger.info("Running inference...")
    all_rows = model.predict_loader(
        loader,
        device=device,
        threshold=threshold,
        id_to_go=id_to_go,
        apply_sigmoid=True,
    )

    logger.info(
        "Collected %d (protein, GO, score) rows after thresholding at %.3f",
        len(all_rows),
        threshold,
    )

    out_path = Path(output_csv)
    if not out_path.is_absolute():
        output_root = run_dir if run_dir is not None else hydra_run_dir
        out_path = output_root / out_path

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(all_rows, columns=["protein_id", "go_term_id", "score"])
    df.to_csv(out_path, index=False)
    if model_label2id is not None:
        label_map_path = write_prediction_label_map(out_path, model_label2id)
        logger.info("Saved prediction label map to %s", label_map_path)

    logger.info("Predictions saved to %s", out_path)


if __name__ == "__main__":
    from profuse.utils.hydra_plugins import register_experiments_searchpath
    register_experiments_searchpath()
    main()
