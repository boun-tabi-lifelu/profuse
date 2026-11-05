from __future__ import annotations

import inspect
from dataclasses import is_dataclass
from typing import Any, Mapping, Optional, Type

import torch.nn as nn
from hydra.utils import get_class, instantiate
from omegaconf import DictConfig, ListConfig, OmegaConf

from profuse.models.hub import MODEL_REGISTRY, ensure_model_registered


def _to_config(cfg: Any) -> DictConfig:
    if isinstance(cfg, DictConfig):
        return cfg
    if is_dataclass(cfg):
        return OmegaConf.create(cfg)
    if isinstance(cfg, Mapping):
        return OmegaConf.create(dict(cfg))
    raise TypeError(f"Expected a mapping-style config, got {type(cfg)}")


def _unwrap_model_config(config: DictConfig) -> DictConfig:
    if "model" in config and isinstance(config.model, (DictConfig, Mapping)):
        return config.model
    return config


def is_base_model_config(config: Any) -> bool:
    cfg = _unwrap_model_config(_to_config(config))
    target = cfg.get("_target_", "")
    return target == "profuse.models.base_model.BaseModel" or (
        "protein_encoder" in cfg and "heads" in cfg
    )


def resolve_model_class(model: Any) -> Type[nn.Module]:
    from profuse.models.base_model import BaseModel

    if isinstance(model, nn.Module):
        return type(model)

    if inspect.isclass(model) and issubclass(model, nn.Module):
        return model

    if isinstance(model, str):
        if "." not in model:
            try:
                ensure_model_registered(model)
            except ValueError:
                pass
        if model in MODEL_REGISTRY:
            return MODEL_REGISTRY[model]
        resolved = get_class(model)
        if not issubclass(resolved, nn.Module):
            raise TypeError(f"Resolved target is not an nn.Module subclass: {resolved}")
        return resolved

    if isinstance(model, (DictConfig, Mapping)) or is_dataclass(model):
        cfg = _unwrap_model_config(_to_config(model))
        if is_base_model_config(cfg):
            return BaseModel
        model_key = cfg.get("model_key", None)
        if model_key is not None:
            ensure_model_registered(model_key)
            model_cls = MODEL_REGISTRY.get(model_key)
            if model_cls is None:
                raise ValueError(
                    f"Unknown model_key '{model_key}'. Import & register the class first."
                )
            return model_cls
        target = cfg.get("_target_", None)
        if target:
            resolved = get_class(target)
            if not issubclass(resolved, nn.Module):
                raise TypeError(f"Resolved target is not an nn.Module subclass: {resolved}")
            return resolved

    raise TypeError(f"Unsupported model reference: {type(model)}")


def build_model_config(model: Any, *, init_kwargs: Optional[Mapping[str, Any]] = None) -> DictConfig:
    if isinstance(model, (DictConfig, Mapping)) or is_dataclass(model):
        cfg = _unwrap_model_config(_to_config(model))
    else:
        model_cls = resolve_model_class(model)
        cfg = OmegaConf.create(
            {"_target_": f"{model_cls.__module__}.{model_cls.__qualname__}"}
        )

    if init_kwargs:
        cfg = OmegaConf.merge(cfg, OmegaConf.create(dict(init_kwargs)))
    return cfg


def _instantiate_base_model(config: DictConfig, *, base_model_cls: Optional[Type[nn.Module]]) -> nn.Module:
    from profuse.models.base_model import BaseModel

    base_cls = base_model_cls or BaseModel
    cfg = _unwrap_model_config(config)

    protein_encoder = instantiate(cfg.protein_encoder)
    pooling = instantiate(cfg.pooling) if "pooling" in cfg else None
    go_encoder = instantiate(cfg.go_encoder) if "go_encoder" in cfg and cfg.go_encoder else None

    if "fusion" in cfg and cfg.fusion:
        fusion_cfg = cfg.fusion
        if isinstance(fusion_cfg, (dict, DictConfig)):
            if "_target_" in fusion_cfg:
                fusion = instantiate(fusion_cfg)
            else:
                fusion = {k: instantiate(v) for k, v in fusion_cfg.items()}
        else:
            fusion = instantiate(fusion_cfg)
    else:
        fusion = None

    if isinstance(cfg.heads, (list, ListConfig)):
        head_cfgs = [base_cls._resolve_head_config(h, protein_encoder, fusion) for h in cfg.heads]
        heads = [instantiate(h) for h in head_cfgs]
    else:
        resolved_head_cfg = base_cls._resolve_head_config(cfg.heads, protein_encoder, fusion)
        heads = [instantiate(resolved_head_cfg)]

    featuriser = instantiate(cfg.featuriser) if "featuriser" in cfg and cfg.featuriser else None
    go_featuriser = (
        instantiate(cfg.go_featuriser) if "go_featuriser" in cfg and cfg.go_featuriser else None
    )
    task_transform = (
        instantiate(cfg.task_transform) if "task_transform" in cfg and cfg.task_transform else None
    )
    # Only passed when configured, so BaseModel subclasses without the argument still build.
    extra_kwargs = {}
    if "hierarchy_constraint" in cfg and cfg.hierarchy_constraint:
        extra_kwargs["hierarchy_constraint"] = instantiate(cfg.hierarchy_constraint)

    return base_cls(
        protein_encoder=protein_encoder,
        pooling=pooling,
        heads=heads,
        go_encoder=go_encoder,
        fusion=fusion,
        featuriser=featuriser,
        go_featuriser=go_featuriser,
        task_transform=task_transform,
        **extra_kwargs,
    )


def instantiate_model(
    model: Any = None,
    *,
    config: Any = None,
    init_kwargs: Optional[Mapping[str, Any]] = None,
    base_model_cls: Optional[Type[nn.Module]] = None,
) -> nn.Module:
    spec = config if config is not None else model
    if spec is None:
        raise ValueError("Either 'model' or 'config' must be provided.")

    if isinstance(spec, nn.Module):
        if init_kwargs:
            raise ValueError("init_kwargs cannot be used when passing an instantiated model.")
        return spec

    if model is not None and config is not None:
        model_cls = resolve_model_class(model)
        if is_dataclass(config):
            if hasattr(model_cls, "from_config"):
                return model_cls.from_config(config)
            raise TypeError(f"{model_cls.__name__} does not implement from_config().")

        cfg = _to_config(config)
        if is_base_model_config(cfg):
            return _instantiate_base_model(cfg, base_model_cls=base_model_cls)
        if "model_key" in cfg and hasattr(model_cls, "from_config_dict"):
            payload = OmegaConf.to_container(cfg, resolve=True)
            return model_cls.from_config_dict(payload)
        if init_kwargs:
            raise ValueError("Pass either config or init_kwargs, not both.")
        if cfg.get("_target_", None):
            return instantiate(cfg)
        return model_cls(**OmegaConf.to_container(cfg, resolve=True))

    if isinstance(spec, (DictConfig, Mapping)) or is_dataclass(spec):
        cfg = build_model_config(spec, init_kwargs=init_kwargs)
        if is_base_model_config(cfg):
            return _instantiate_base_model(cfg, base_model_cls=base_model_cls)
        if "model_key" in cfg:
            model_cls = resolve_model_class(cfg)
            if hasattr(model_cls, "from_config_dict"):
                payload = OmegaConf.to_container(cfg, resolve=True)
                return model_cls.from_config_dict(payload)
        return instantiate(cfg)

    model_cls = resolve_model_class(spec)
    return model_cls(**dict(init_kwargs or {}))
