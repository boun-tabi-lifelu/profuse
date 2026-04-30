#!/usr/bin/env python
"""
Push a trained checkpoint to HuggingFace Hub.

Usage:
    python scripts/push_checkpoint_to_hub.py \
        --checkpoint <path_to_best_model.ckpt> \
        --repo-id <org/repo-name> \
        [--private] \
        [--token <hf_token>]
"""
import argparse
import sys
import logging
import torch

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Push a ProFuSE checkpoint to HuggingFace Hub")
    parser.add_argument("--checkpoint", required=True, help="Path to .ckpt file")
    parser.add_argument("--repo-id", required=True, help="HF repo id, e.g. lifelu/deepgoplus-cafa3-mfo")
    parser.add_argument("--private", action="store_true", default=False)
    parser.add_argument("--token", default=None, help="HF token (or set HF_TOKEN env var)")
    parser.add_argument("--commit-message", default="Upload ProFuSE model checkpoint")
    args = parser.parse_args()

    import os
    token = args.token or os.environ.get("HF_TOKEN")

    logger.info("Loading checkpoint: %s", args.checkpoint)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)

    hyper_params = ckpt.get("hyper_parameters", {})

    from omegaconf import OmegaConf, DictConfig
    # save_hyperparameters(cfg) stores the DictConfig fields flat (not nested under 'cfg')
    cfg = hyper_params.get("cfg", None)
    if cfg is None:
        # Reconstruct cfg from the flat hyper_parameters dict
        cfg = OmegaConf.create(hyper_params)
    elif not isinstance(cfg, DictConfig):
        cfg = OmegaConf.create(cfg)
    logger.info("Config reconstructed. Top-level keys: %s", list(cfg.keys()))

    logger.info("Instantiating model from config...")
    from profuse.models.lightning_module import BaseLightningModule
    lightning_module = BaseLightningModule(cfg)

    # Load weights — strip the "model." prefix that PL adds
    state_dict = ckpt["state_dict"]
    model_state = {k.removeprefix("model."): v for k, v in state_dict.items() if k.startswith("model.")}
    missing, unexpected = lightning_module.model.load_state_dict(model_state, strict=True)
    if missing:
        logger.warning("Missing keys: %s", missing)
    if unexpected:
        logger.warning("Unexpected keys: %s", unexpected)
    logger.info("Weights loaded successfully.")

    model = lightning_module.model
    if hasattr(model, "push_to_hub"):
        logger.info("Pushing via push_to_hub()...")
        model.push_to_hub(
            repo_id=args.repo_id,
            private=args.private,
            commit_message=args.commit_message,
            token=token,
        )
    else:
        # BaseModel doesn't inherit ProfuseHubMixin — push the raw files via huggingface_hub
        import shutil, tempfile, json
        from huggingface_hub import HfApi
        from omegaconf import OmegaConf

        api = HfApi()
        api.create_repo(repo_id=args.repo_id, private=args.private, token=token, exist_ok=True)

        with tempfile.TemporaryDirectory() as tmp:
            # 1) copy checkpoint
            ckpt_dst = f"{tmp}/best_model.ckpt"
            shutil.copy2(args.checkpoint, ckpt_dst)

            # 2) save config.json
            cfg_dict = OmegaConf.to_container(cfg, resolve=False, throw_on_missing=False)
            with open(f"{tmp}/config.json", "w") as f:
                json.dump(cfg_dict, f, indent=2)

            # 3) upload folder
            api.upload_folder(
                folder_path=tmp,
                repo_id=args.repo_id,
                token=token,
                commit_message=args.commit_message,
            )

    logger.info("Done! Model available at https://huggingface.co/%s", args.repo_id)


if __name__ == "__main__":
    main()
