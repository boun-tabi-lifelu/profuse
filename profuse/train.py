import hydra
import logging
import copy
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from profuse.models.base_model import BaseModel
from profuse.models.lightning_module import BaseLightningModule
from profuse.models.losses.base import BaseObjective
from profuse.data.modules.datamodule import ProteinDataModule
from profuse.data.runtime_split import run_runtime_split
from profuse.logger import BaseLogger
from profuse.callback import BaseCallback
from profuse.evaluation.utils import save_predictions_to_csv
from pytorch_lightning import Trainer
from pathlib import Path



logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@hydra.main(config_path="conf", config_name="train", version_base="1.1")
def main(cfg: DictConfig):

    # Hydra run dir ---
    run_dir = Path(HydraConfig.get().run.dir)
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

    logger.info("Hydra config:\n %s", OmegaConf.to_yaml(cfg))


    logger.info("Loading dataset with config: %s", cfg.dataset)
    loader = ProteinDataModule(**cfg.dataset)
    if loader.device is None:
        loader.device = cfg.trainer.accelerator
    loader.setup()
    logger.info("Dataset loaded: %s", loader)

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
        label2id = copy.deepcopy(loader.mgr.go_terms_to_ids)       # {"GO:xxx": 0}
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
        predictions = trainer.predict(model=lightning_module, dataloaders=dataloader, ckpt_path=ckpt_path)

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
    
    if cfg.get("save_model"):
        # Available only for Hub-capable models
        logger.info("Saving model to disk")
        save_dir = run_dir / "saved_model"
        # check if model has save_pretrained
        if lightning_module.model is None or not hasattr(lightning_module.model, "save_pretrained"):
            logger.error("Model does not support save_pretrained method; cannot save.")
            return
         
        lightning_module.model.save_pretrained(save_dir)
        logger.info(f"Model saved to {save_dir}")
        lightning_module.model.push_to_hub(
            repo_id=cfg.save_model.repo_name,
            organization=cfg.save_model.get("organization", None),
            private=cfg.save_model.get("private", False),
            commit_message=cfg.save_model.get("commit_message", "Initial commit"),
        )
        logger.info(f"Model pushed to hub: {cfg.save_model.repo_name}")

if __name__ == "__main__":
    from profuse.utils.hydra_plugins import register_experiments_searchpath
    register_experiments_searchpath()
    main()
