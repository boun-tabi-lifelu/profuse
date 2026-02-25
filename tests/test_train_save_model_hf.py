from pathlib import Path

import pytest
from omegaconf import OmegaConf

from profuse.train import _resolve_hf_repo_id, _save_and_push_model_if_requested


class _DummyHubModel:
    def __init__(self):
        self.saved_dirs = []
        self.push_calls = []

    def save_pretrained(self, save_dir):
        self.saved_dirs.append(Path(save_dir))

    def push_to_hub(self, **kwargs):
        self.push_calls.append(kwargs)


def test_resolve_hf_repo_id_prefers_repo_id():
    cfg = OmegaConf.create(
        {
            "repo_id": "my-org/my-model",
            "organization": "ignored-org",
            "repo_name": "ignored-name",
        }
    )
    assert _resolve_hf_repo_id(cfg) == "my-org/my-model"


def test_resolve_hf_repo_id_uses_legacy_org_and_name():
    cfg = OmegaConf.create({"organization": "my-org", "repo_name": "my-model"})
    assert _resolve_hf_repo_id(cfg) == "my-org/my-model"


def test_save_and_push_model_local_only(tmp_path):
    cfg = OmegaConf.create(
        {
            "save_local": True,
            "local_subdir": "saved_model",
            "push_to_hub": False,
        }
    )
    model = _DummyHubModel()
    _save_and_push_model_if_requested(model, tmp_path, cfg)

    assert model.saved_dirs == [tmp_path / "saved_model"]
    assert model.push_calls == []


def test_save_and_push_model_pushes_with_resolved_repo_id(tmp_path):
    cfg = OmegaConf.create(
        {
            "save_local": False,
            "push_to_hub": True,
            "organization": "my-org",
            "repo_name": "my-model",
            "private": True,
            "commit_message": "upload checkpoint",
            "token": "hf_token",
        }
    )
    model = _DummyHubModel()
    _save_and_push_model_if_requested(model, tmp_path, cfg)

    assert model.saved_dirs == []
    assert len(model.push_calls) == 1
    push_kwargs = model.push_calls[0]
    assert push_kwargs["repo_id"] == "my-org/my-model"
    assert push_kwargs["private"] is True
    assert push_kwargs["commit_message"] == "upload checkpoint"
    assert push_kwargs["token"] == "hf_token"


def test_save_and_push_model_requires_repo_id_when_pushing(tmp_path):
    cfg = OmegaConf.create(
        {
            "save_local": False,
            "push_to_hub": True,
        }
    )
    with pytest.raises(ValueError, match="save_model.push_to_hub=true requires"):
        _save_and_push_model_if_requested(_DummyHubModel(), tmp_path, cfg)
