import types
from pathlib import Path

from omegaconf import OmegaConf

from profuse import train as train_module


def test_main_ensures_dataset_manager_ready_before_autodetecting_num_classes(monkeypatch, tmp_path):
    calls = {}

    class _DummyMgr:
        def __init__(self):
            self.go_terms_to_ids = {}
            self.support_threshold = 50

        def ensure_ready(self):
            calls["ensure_ready_called"] = True
            self.go_terms_to_ids = {"GO:0000001": 0, "GO:0000002": 1}

        def save_go_terms_to_ids(self, path):
            Path(path).write_text('{"GO:0000001": 0, "GO:0000002": 1}')

    class _DummyDataModule:
        def __init__(self, **kwargs):
            calls["dataset_kwargs"] = kwargs
            self.mgr = _DummyMgr()
            self.device = None

        def setup(self, stage=None):
            calls["setup_stage"] = stage

    class _DummyModel:
        def bind_dataset(self, mgr):
            calls["bound_label_map"] = dict(mgr.go_terms_to_ids)

    class _DummyLightningModule:
        def __init__(self, cfg):
            calls["num_classes_at_model_init"] = cfg.dataset.num_classes
            calls["label2id_at_model_init"] = dict(cfg.model.label2id)
            calls["id2label_at_model_init"] = dict(cfg.model.id2label)
            self.model = _DummyModel()

    class _DummyTrainer:
        def __init__(self, **kwargs):
            calls["trainer_kwargs"] = kwargs

        def fit(self, lightning_module, loader):
            calls["fit_called"] = True

    class _DummyLogger:
        def log_hyperparams(self, cfg):
            calls["logged_num_classes"] = cfg.dataset.num_classes

    monkeypatch.setattr(
        train_module,
        "HydraConfig",
        types.SimpleNamespace(
            get=lambda: types.SimpleNamespace(run=types.SimpleNamespace(dir=str(tmp_path / "run")))
        ),
    )
    monkeypatch.setattr(train_module, "ProteinDataModule", _DummyDataModule)
    monkeypatch.setattr(train_module, "BaseLightningModule", _DummyLightningModule)
    monkeypatch.setattr(train_module, "Trainer", _DummyTrainer)
    monkeypatch.setattr(
        train_module,
        "BaseLogger",
        types.SimpleNamespace(from_config=lambda cfg: _DummyLogger()),
    )
    monkeypatch.setattr(
        train_module,
        "BaseCallback",
        types.SimpleNamespace(from_config=lambda cfg: None),
    )
    monkeypatch.setattr(train_module, "run_runtime_split", lambda *args, **kwargs: None)

    cfg = OmegaConf.create(
        {
            "trainer": {"accelerator": "cpu"},
            "dataset": {
                "source": "data/benchmarks/cafa3_random_tv",
                "format": None,
                "aspect": "BPO",
                "dataset_name": "cafa3_random_tv",
                "download_if_missing": False,
                "transform_labels": True,
                "report_stats": False,
                "num_classes": None,
                "dataset_type": "sequence",
            },
            "model": {
                "label2id": None,
                "id2label": None,
            },
            "callbacks": {},
            "logger": {},
            "split_runtime": None,
            "test": False,
        }
    )

    train_module.main.__wrapped__(cfg)

    assert calls["ensure_ready_called"] is True
    assert calls["num_classes_at_model_init"] == 2
    assert calls["label2id_at_model_init"] == {"GO:0000001": 0, "GO:0000002": 1}
    assert calls["id2label_at_model_init"] == {0: "GO:0000001", 1: "GO:0000002"}
    assert calls["bound_label_map"] == {"GO:0000001": 0, "GO:0000002": 1}
    assert calls["fit_called"] is True
    assert cfg.dataset.support_threshold == 50
    assert Path(cfg.dataset.label_map_path).exists()
