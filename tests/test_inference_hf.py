import json
import sys
import types

from omegaconf import OmegaConf

from profuse import inference as inference_module
from profuse.inference import _load_model_from_hf, _extract_id_to_go_from_model


class _DummyModelClass:
    last_call = None

    @classmethod
    def from_pretrained(cls, repo_id, **kwargs):
        cls.last_call = {"repo_id": repo_id, "kwargs": kwargs}
        return {"loaded": True, "repo_id": repo_id}


def test_load_model_from_hf_uses_registry_and_repo(monkeypatch, tmp_path):
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({"model_key": "dummy_model"}))

    hf_module = types.ModuleType("huggingface_hub")

    def fake_hf_hub_download(**kwargs):
        assert kwargs["repo_id"] == "my-org/my-profuse-model"
        assert kwargs["filename"] == "config.json"
        return str(cfg_path)

    hf_module.hf_hub_download = fake_hf_hub_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hf_module)
    model_registry = {"dummy_model": _DummyModelClass}
    monkeypatch.setattr(inference_module, "_get_model_registry", lambda: model_registry)

    cfg = OmegaConf.create(
        {
            "inference": {
                "hf_repo_id": "my-org/my-profuse-model",
                "hf_revision": "main",
                "hf_cache_dir": "/tmp/hf-cache",
                "hf_local_files_only": True,
                "hf_token": "token-xyz",
                "strict": False,
            }
        }
    )

    model = _load_model_from_hf(cfg, map_location="cpu")
    assert model["loaded"] is True
    assert _DummyModelClass.last_call["repo_id"] == "my-org/my-profuse-model"
    assert _DummyModelClass.last_call["kwargs"]["revision"] == "main"
    assert _DummyModelClass.last_call["kwargs"]["cache_dir"] == "/tmp/hf-cache"
    assert _DummyModelClass.last_call["kwargs"]["local_files_only"] is True
    assert _DummyModelClass.last_call["kwargs"]["token"] == "token-xyz"


def test_extract_id_to_go_from_model_prefers_id2label():
    class _Model:
        id2label = {"0": "GO:0000001", 1: "GO:0000002"}
        label2id = {"GO:9999999": 0}

    id_to_go = _extract_id_to_go_from_model(_Model())
    assert id_to_go == {0: "GO:0000001", 1: "GO:0000002"}


def test_extract_id_to_go_from_model_falls_back_to_label2id():
    class _Model:
        id2label = None
        label2id = {"GO:0001111": 0, "GO:0002222": 1}

    id_to_go = _extract_id_to_go_from_model(_Model())
    assert id_to_go == {0: "GO:0001111", 1: "GO:0002222"}
