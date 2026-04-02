import hydra
import logging
import copy
from typing import Optional
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from profuse.models.lightning_module import BaseLightningModule
from profuse.data.modules.datamodule import ProteinDataModule
from profuse.data.runtime_split import run_runtime_split
from profuse.logger import BaseLogger
from profuse.callback import BaseCallback
from profuse.evaluation.utils import save_predictions_to_csv
from profuse.label_space import normalize_label2id
from pytorch_lightning import Trainer
from pathlib import Path



logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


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

    logger.debug("Hydra config:\n %s", OmegaConf.to_yaml(cfg))


    logger.info("Loading dataset with config: %s", cfg.dataset)
    loader = ProteinDataModule(**cfg.dataset)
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
        # PyTorch 2.6+ compatibility: allow loading checkpoints with configs/callbacks
        # Safe for internally generated checkpoints
        # limit_train_batches=3,    #  only 10 training batches
        # limit_val_batches=3,       # only 10 validation batches
        # limit_test_batches=10,      # only 10 test batches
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

        dataloader = loader.test_dataloader() if hasattr(loader, "test_dataloader") else loader.get_test_loader()
        if dataloader is None:
            logger.warning("No test dataloader available; skipping testing.")
            return
        # PyTorch 2.6+ changed weights_only default to True, but our checkpoints
        # contain OmegaConf/typing objects via save_hyperparameters(). We trust
        # our own checkpoints, so weights_only=False is safe here.
        # Patch torch.load directly to force weights_only=False for checkpoint loading.
        import torch as _torch
        _orig_torch_load = _torch.load
        def _patched_torch_load(f, map_location=None, pickle_module=None, **kwargs):
            kwargs['weights_only'] = False
            if pickle_module is not None:
                return _orig_torch_load(f, map_location=map_location, pickle_module=pickle_module, **kwargs)
            return _orig_torch_load(f, map_location=map_location, **kwargs)
        _torch.load = _patched_torch_load
        try:
            predictions = trainer.predict(model=lightning_module, dataloaders=dataloader, ckpt_path=ckpt_path)
        finally:
            _torch.load = _orig_torch_load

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
