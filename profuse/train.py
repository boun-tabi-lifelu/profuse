import hydra
import logging
import copy
from typing import Optional
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from profuse.data.modules.loader_defaults import resolve_loader_settings
from profuse.models.lightning_module import BaseLightningModule
from profuse.models.utils import load_torch_checkpoint
from profuse.data.modules.datamodule import ProteinDataModule, compute_pos_weight_from_records
from profuse.data.runtime_split import run_runtime_split
from profuse.logger import BaseLogger
from profuse.callback import BaseCallback
from profuse.evaluation.utils import save_predictions_to_csv
from profuse.label_space import normalize_label2id
from pytorch_lightning import Trainer
from pathlib import Path



logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _iter_precomputed_cfgs(model_cfg: DictConfig):
    precomputed_cfg = OmegaConf.select(model_cfg, "featuriser.cfg.precomputed_cfg")
    if precomputed_cfg is None:
        return []
    if OmegaConf.is_list(precomputed_cfg):
        return list(precomputed_cfg)
    return [precomputed_cfg]


def _model_uses_residue_precomputed_embeddings(model_cfg: DictConfig) -> bool:
    for source_cfg in _iter_precomputed_cfgs(model_cfg):
        level = source_cfg.get("level", None)
        if str(level).lower() == "residue":
            return True
    return False


def _resolve_dataset_loader_config(cfg: DictConfig) -> None:
    requested_profile = str(cfg.dataset.get("loader_profile", "auto")).lower()
    resolved_profile = requested_profile
    if requested_profile == "auto":
        resolved_profile = (
            "low_ram"
            if _model_uses_residue_precomputed_embeddings(cfg.model)
            else "standard"
        )

    resolved_loader_cfg = resolve_loader_settings(
        loader_profile=resolved_profile,
        num_workers=cfg.dataset.get("num_workers", None),
        pin_memory=cfg.dataset.get("pin_memory", None),
        persistent_workers=cfg.dataset.get("persistent_workers", None),
        prefetch_factor=cfg.dataset.get("prefetch_factor", None),
        accelerator=cfg.trainer.get("accelerator", None),
    )

    for key, value in resolved_loader_cfg.items():
        OmegaConf.update(cfg, f"dataset.{key}", value, force_add=True)

    logger.info(
        "Resolved dataset loader profile '%s': num_workers=%s, pin_memory=%s, "
        "persistent_workers=%s, prefetch_factor=%s",
        cfg.dataset.loader_profile,
        cfg.dataset.num_workers,
        cfg.dataset.pin_memory,
        cfg.dataset.persistent_workers,
        cfg.dataset.prefetch_factor,
    )


def _resolve_hf_repo_id(save_cfg: DictConfig) -> Optional[str]:
    repo_id = save_cfg.get("repo_id", None)
    if repo_id:
        return repo_id

    repo_name = save_cfg.get("repo_name", None)
    organization = save_cfg.get("organization", None)
    if organization and repo_name:
        return f"{organization}/{repo_name}"

    if repo_name:
        return repo_name

    return None


def _save_and_push_model_if_requested(model, run_dir: Path, save_cfg: DictConfig) -> None:
    if model is None:
        raise ValueError("No model is available for save_model workflow.")

    if not hasattr(model, "save_pretrained"):
        raise TypeError("Model does not support save_pretrained(); cannot use save_model.")

    save_local = bool(save_cfg.get("save_local", True))
    push_to_hub = save_cfg.get("push_to_hub", None)
    if push_to_hub is None:
        # Backward compatibility: older configs implied push when repo_name existed.
        push_to_hub = save_cfg.get("repo_name", None) is not None
    push_to_hub = bool(push_to_hub)

    if not save_local and not push_to_hub:
        logger.info(
            "save_model is enabled but both save_local and push_to_hub are false; skipping."
        )
        return

    save_dir = run_dir / save_cfg.get("local_subdir", "saved_model")
    if save_local:
        logger.info("Saving model to disk: %s", save_dir)
        model.save_pretrained(save_dir)
        logger.info("Model saved to %s", save_dir)

    if not push_to_hub:
        return

    repo_id = _resolve_hf_repo_id(save_cfg)
    if not repo_id:
        raise ValueError(
            "save_model.push_to_hub=true requires save_model.repo_id "
            "or (save_model.organization + save_model.repo_name)."
        )

    model.push_to_hub(
        repo_id=repo_id,
        private=bool(save_cfg.get("private", False)),
        commit_message=save_cfg.get("commit_message", "Initial commit"),
        token=save_cfg.get("token", None),
    )
    logger.info("Model pushed to HF Hub: %s", repo_id)


_POS_WEIGHT_TARGETS = frozenset({
    "profuse.models.losses.classification.BCEWithLogitsPerClassPosWeightLoss",
    "profuse.models.losses.interlabelgo.InterLabelCompositeLoss",
})


def _resolve_objective_pos_weight(cfg: DictConfig, loader: ProteinDataModule) -> None:
    objective_cfg = cfg.get("objective")
    if objective_cfg is None:
        return

    target = objective_cfg.get("_target_", None)
    if target not in _POS_WEIGHT_TARGETS:
        return
    if objective_cfg.get("pos_weight", None) is not None:
        return

    pos_weight = compute_pos_weight_from_records(loader.mgr.get_split_records("train"))
    if pos_weight is None:
        logger.warning(
            "Could not derive objective.pos_weight from train labels; "
            "falling back to batch-local weights."
        )
        return

    OmegaConf.update(
        cfg,
        "objective.pos_weight",
        [float(v) for v in pos_weight.tolist()],
        force_add=True,
    )
    logger.info("Resolved objective.pos_weight from train split labels.")


@hydra.main(config_path="conf", config_name="train", version_base="1.1")
def main(cfg: DictConfig):

    # Hydra run dir ---
    run_dir = Path(HydraConfig.get().run.dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Hydra run dir: {run_dir}")

    # Ensure trainer.default_root_dir points to Hydrating run dir ---
    if "default_root_dir" not in cfg.trainer or cfg.trainer.default_root_dir is None:
        cfg.trainer.default_root_dir = str(run_dir)

    split_dir = run_runtime_split(
        cfg.get("split_runtime"),
        cfg.dataset,
        default_output_dir=run_dir / "splits",
    )
    if split_dir is not None:
        logger.info("Using runtime-generated split at %s", split_dir)
        OmegaConf.update(cfg, "dataset.source", str(split_dir), force_add=True)
        OmegaConf.update(cfg, "dataset.format", None, force_add=True)
        OmegaConf.update(cfg, "dataset.dataset_name", None, force_add=True)
        OmegaConf.update(cfg, "dataset.download_if_missing", False, force_add=True)

    _resolve_dataset_loader_config(cfg)

    logger.debug("Hydra config:\n %s", OmegaConf.to_yaml(cfg))


    logger.info("Loading dataset with config: %s", cfg.dataset)
    input_featuriser = None
    if bool(cfg.dataset.get("featurize_in_dataloader", False)):
        featuriser_cfg = OmegaConf.select(cfg, "model.featuriser")
        if featuriser_cfg is not None:
            input_featuriser = instantiate(featuriser_cfg)
            OmegaConf.update(cfg, "model.featuriser", None, force_add=True)
            logger.info(
                "Moved model.featuriser into DataLoader workers; disabled model.featuriser."
            )

    dataset_kwargs = OmegaConf.to_container(cfg.dataset, resolve=True)
    for hydra_key in ("_target_", "_recursive_", "_convert_"):
        dataset_kwargs.pop(hydra_key, None)
    dataset_kwargs["input_featuriser"] = input_featuriser
    loader = ProteinDataModule(**dataset_kwargs)
    if loader.device is None:
        loader.device = cfg.trainer.accelerator

    # Ensure the manager has loaded the dataset before deriving label-space-dependent
    # config like num_classes/label maps. Trainer.fit() will still call setup() later
    # to construct torch datasets and dataloaders.
    loader.mgr.ensure_ready()

    if OmegaConf.select(cfg, "dataset.support_threshold") is None and loader.mgr.support_threshold is not None:
        OmegaConf.update(
            cfg,
            "dataset.support_threshold",
            int(loader.mgr.support_threshold),
            force_add=True,
        )

    label_map_path = run_dir / "go_terms_to_ids.json"
    loader.mgr.save_go_terms_to_ids(str(label_map_path))
    OmegaConf.update(cfg, "dataset.label_map_path", str(label_map_path), force_add=True)

    # Auto-detect num_classes if not provided
    if cfg.dataset.num_classes is None:
        num_classes = len(loader.mgr.go_terms_to_ids)
        logger.info(f"Auto-detected num_classes: {num_classes}")
        cfg.dataset.num_classes = num_classes

    # Inject go_featuriser.term2id from runtime label map (supports data filtering)
    if OmegaConf.select(cfg, "model.go_featuriser") is not None and OmegaConf.select(cfg, "model.go_featuriser.term2id") is None:
        OmegaConf.update(
            cfg, "model.go_featuriser.term2id",
            loader.mgr.go_terms_to_ids, force_add=True,
        )

    # Inject label2id/id2label into model config for models that need it at instantiation
    # go_terms_to_ids = {"GO:xxxx": 0, ...}  (term → int)
    if hasattr(cfg.model, "id2label") or hasattr(cfg.model, "label2id"):
        label2id = normalize_label2id(copy.deepcopy(loader.mgr.go_terms_to_ids))       # {"GO:xxx": 0}
        id2label = {v: k for k, v in label2id.items()}              # {0: "GO:xxx"}
        OmegaConf.update(cfg, "model.label2id", label2id, force_add=True)
        OmegaConf.update(cfg, "model.id2label", id2label, force_add=True)

    _resolve_objective_pos_weight(cfg, loader)

    # Resolve dataset-dependent interpolations now that the dataset manager is ready.
    # This makes ${dataset.num_classes}, ${dataset.label_map_path}, etc. concrete.
    OmegaConf.resolve(cfg)
    lightning_module = BaseLightningModule(cfg) # model, objective)

    # Bind runtime dataset info (label maps, etc.) — each model pulls what it needs
    lightning_module.model.bind_dataset(loader.mgr)
    logger.info("Lightning module initialized %s", lightning_module)

    
    callbacks = [
        BaseCallback.from_config(cb_cfg)
        for name, cb_cfg in cfg.callbacks.items()
        if name != "_self_"
    ]
    trainer_logger = BaseLogger.from_config(cfg.logger)

    trainer = Trainer(**cfg.trainer,
        callbacks=callbacks,
        logger=trainer_logger,
        #limit_train_batches=10,    #  only 10 training batches
        #limit_val_batches=10,       # only 10 validation batches
        #limit_test_batches=10,      # only 10 test batches
    )

    trainer_logger.log_hyperparams(cfg)
    logger.info("Starting training")
    trainer.fit(lightning_module, loader)

    if cfg.get("test"):
        logger.info("Starting testing!")
        # resolve best checkpoint (or use provided)
        ckpt_path = cfg.get("ckpt_path") or trainer.checkpoint_callback.best_model_path or None
        if ckpt_path is None or ckpt_path == "":
            logger.warning("No best checkpoint found; using current weights for prediction.")
            ckpt_path = None

        loader.setup(stage="test")

        dataloader = (
            loader.test_dataloader()
            if hasattr(loader, "test_dataloader")
            else loader.get_test_loader()
        )
        if dataloader is None:
            logger.warning("No test dataloader available; skipping testing.")
            return
        if ckpt_path is not None:
            checkpoint = load_torch_checkpoint(ckpt_path, map_location="cpu")
            state_dict = (
                checkpoint["state_dict"]
                if isinstance(checkpoint, dict) and "state_dict" in checkpoint
                else checkpoint
            )
            if not isinstance(state_dict, dict):
                raise TypeError(
                    f"Checkpoint at {ckpt_path} did not resolve to a state_dict-compatible mapping."
                )
            lightning_module.load_state_dict(state_dict)

        predictions = trainer.predict(
            model=lightning_module,
            dataloaders=dataloader,
            ckpt_path=None,
        )

        # Handle output directory similar to baseline.py
        output_dir_cfg = cfg.get("output_dir")
        if output_dir_cfg:
            output_root = output_dir_cfg
        else:
            # Default to checkpoint directory
            output_root = Path(trainer.checkpoint_callback.dirpath or ".")
        
        output_dir = Path(output_root)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate filename with incremental numbering if file exists
        aspect = cfg.dataset.get("aspect", "MFO")
        model_name = cfg.get("exp_name", "model")
        base_filename = f"predictions_{aspect}_{model_name}.csv"
        output_path = output_dir / base_filename
        
        if output_path.exists():
            counter = 1
            while output_path.exists():
                output_path = output_dir / f"predictions_{aspect}_{model_name}_{counter}.csv"
                counter += 1
        
        csv_path = save_predictions_to_csv(
            predictions, 
            output_dir, 
            loader.mgr.go_terms_to_ids,
            filename=output_path.name
        )
        logger.info(f"Predictions saved to {csv_path}")
    
    save_cfg = cfg.get("save_model", None)
    if save_cfg is not None:
        # Backward compatibility: if `enabled` key is absent, keep legacy enabled behavior.
        enabled = save_cfg.get("enabled", None)
        if enabled is None:
            enabled = True
        if bool(enabled):
            _save_and_push_model_if_requested(lightning_module.model, run_dir, save_cfg)

if __name__ == "__main__":
    from profuse.utils.hydra_plugins import register_experiments_searchpath
    register_experiments_searchpath()
    main()
