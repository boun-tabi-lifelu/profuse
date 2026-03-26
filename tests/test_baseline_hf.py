from omegaconf import OmegaConf
import pytest

from profuse.baseline import (
    _resolve_baseline_repo_id,
    _load_baseline_from_hub_if_requested,
    _push_baseline_to_hub_if_requested,
)


class _DummyHubBaseline:
    last_push_kwargs = None
    last_from_pretrained = None

    @classmethod
    def from_pretrained(cls, repo_id, **kwargs):
        cls.last_from_pretrained = {"repo_id": repo_id, "kwargs": kwargs}
        return cls()

    def push_to_hub(self, **kwargs):
        type(self).last_push_kwargs = kwargs


def test_resolve_baseline_repo_id_prefers_explicit_repo():
    baseline_cfg = OmegaConf.create(
        {"hub_repo_id": "org/explicit-repo", "hub_repo_prefix": "ignored-org"}
    )
    repo_id = _resolve_baseline_repo_id(
        baseline_cfg, dataset_name="cafa5", baseline_type="mmseqs2"
    )
    assert repo_id == "org/explicit-repo"


def test_resolve_baseline_repo_id_uses_prefix_fallback():
    baseline_cfg = OmegaConf.create({"hub_repo_prefix": "profuse-org"})
    repo_id = _resolve_baseline_repo_id(
        baseline_cfg, dataset_name="cafa5", baseline_type="diamond"
    )
    assert repo_id == "profuse-org/cafa5_diamond"


def test_load_baseline_from_hub_if_requested_calls_from_pretrained():
    cfg = OmegaConf.create(
        {
            "baseline": {
                "load_from_hub": True,
                "hub_repo_id": "org/cafa5_mmseqs2",
                "hub_revision": "main",
                "hub_cache_dir": "/tmp/profuse-cache",
                "hub_token": "token-123",
                "hub_local_files_only": False,
            }
        }
    )
    model = _DummyHubBaseline()
    loaded = _load_baseline_from_hub_if_requested(
        model,
        cfg,
        dataset_name="cafa5",
        baseline_type="mmseqs2",
    )

    assert isinstance(loaded, _DummyHubBaseline)
    assert _DummyHubBaseline.last_from_pretrained["repo_id"] == "org/cafa5_mmseqs2"
    assert _DummyHubBaseline.last_from_pretrained["kwargs"]["revision"] == "main"
    assert _DummyHubBaseline.last_from_pretrained["kwargs"]["cache_dir"] == "/tmp/profuse-cache"
    assert _DummyHubBaseline.last_from_pretrained["kwargs"]["token"] == "token-123"


def test_push_baseline_to_hub_if_requested_passes_expected_kwargs():
    cfg = OmegaConf.create(
        {
            "baseline": {
                "push_to_hub": True,
                "hub_repo_prefix": "profuse-org",
                "hub_private": False,
                "hub_commit_message": "baseline artifact upload",
                "hub_token": "abc",
            }
        }
    )
    model = _DummyHubBaseline()
    _push_baseline_to_hub_if_requested(
        model,
        cfg,
        dataset_name="cafa5",
        baseline_type="blast",
    )

    assert _DummyHubBaseline.last_push_kwargs["repo_id"] == "profuse-org/cafa5_blast"
    assert _DummyHubBaseline.last_push_kwargs["private"] is False
    assert _DummyHubBaseline.last_push_kwargs["commit_message"] == "baseline artifact upload"
    assert _DummyHubBaseline.last_push_kwargs["token"] == "abc"


def test_load_baseline_from_hub_requires_repo_id_or_prefix():
    cfg = OmegaConf.create({"baseline": {"load_from_hub": True}})
    with pytest.raises(ValueError, match="baseline.load_from_hub=true"):
        _load_baseline_from_hub_if_requested(
            _DummyHubBaseline(),
            cfg,
            dataset_name=None,
            baseline_type="diamond",
        )
