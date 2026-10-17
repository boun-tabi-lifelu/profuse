import types
from pathlib import Path

from omegaconf import OmegaConf

from profuse import train as train_module
from profuse.data.modules.loader_defaults import resolve_loader_settings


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


def test_main_smoke_train_reaches_fit_with_explicit_head_dims(monkeypatch, tmp_path):
    calls = {}

    class _DummyMgr:
        def __init__(self):
            self.go_terms_to_ids = {}
            self.support_threshold = None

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
            calls["head_output_dim"] = cfg.model.heads.output_dim
            calls["head_hidden_dims"] = list(cfg.model.heads.hidden_dims)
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
                "aspect": "MFO",
                "dataset_name": "cafa3_random_tv",
                "download_if_missing": False,
                "transform_labels": True,
                "report_stats": False,
                "num_classes": None,
                "dataset_type": "sequence",
            },
            "model": {
                "heads": {
                    "_target_": "profuse.models.prediction_heads.classifier.FunctionPredictionHead",
                    "output_dim": 2,
                    "hidden_dims": [2],
                    "dropout": 0.0,
                    "activation": "relu",
                },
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
    assert calls["head_output_dim"] == 2
    assert calls["head_hidden_dims"] == [2]
    assert calls["bound_label_map"] == {"GO:0000001": 0, "GO:0000002": 1}
    assert calls["fit_called"] is True
    assert Path(cfg.dataset.label_map_path).exists()


def test_main_loads_prediction_checkpoint_without_patching_torch(monkeypatch, tmp_path):
    calls = {}

    class _DummyMgr:
        def __init__(self):
            self.go_terms_to_ids = {"GO:0000001": 0}
            self.support_threshold = None

        def ensure_ready(self):
            calls["ensure_ready_called"] = True

        def save_go_terms_to_ids(self, path):
            Path(path).write_text('{"GO:0000001": 0}')

    class _DummyDataModule:
        def __init__(self, **kwargs):
            self.mgr = _DummyMgr()
            self.device = None

        def setup(self, stage=None):
            calls["setup_stage"] = stage

        def test_dataloader(self):
            return ["dummy-batch"]

    class _DummyModel:
        def bind_dataset(self, mgr):
            calls["bound_label_map"] = dict(mgr.go_terms_to_ids)

    class _DummyLightningModule:
        def __init__(self, cfg):
            self.model = _DummyModel()

        def load_state_dict(self, state_dict):
            calls["loaded_state_dict"] = state_dict

    class _DummyTrainer:
        def __init__(self, **kwargs):
            self.checkpoint_callback = types.SimpleNamespace(
                best_model_path=str(tmp_path / "best.ckpt"),
                dirpath=str(tmp_path / "checkpoints"),
            )

        def fit(self, lightning_module, loader):
            calls["fit_called"] = True

        def predict(self, model, dataloaders, ckpt_path=None):
            calls["predict_ckpt_path"] = ckpt_path
            calls["predict_dataloaders"] = dataloaders
            return [{"protein_id": "P1"}]

    class _DummyLogger:
        def log_hyperparams(self, cfg):
            calls["logged_hparams"] = True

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
    monkeypatch.setattr(
        train_module,
        "load_torch_checkpoint",
        lambda path, map_location="cpu": {"state_dict": {"model.weight": 1}},
    )
    monkeypatch.setattr(
        train_module,
        "save_predictions_to_csv",
        lambda predictions, output_dir, label_map, filename: output_dir / filename,
    )
 
    cfg = OmegaConf.create(
        {
          
            "dataset": {
                "source": "data/benchmarks/cafa3",
                "format": None,
                "aspect": "MFO",
                "dataset_name": "cafa3",
                "download_if_missing": False,
                "transform_labels": True,
                "report_stats": False,
                "num_classes": 1,
                "dataset_type": "sequence",
            },
            "model": {
                "label2id": None,
                "id2label": None,
            },
            "callbacks": {},
            "logger": {},
            "trainer": {
                "accelerator": None,
            },
            "split_runtime": None,
            "test": True,
            "exp_name": "compat_predict",
            "output_dir": str(tmp_path / "predictions"),
        }
    )

    train_module.main.__wrapped__(cfg)

    assert calls["ensure_ready_called"] is True
    assert calls["fit_called"] is True
    assert calls["loaded_state_dict"] == {"model.weight": 1}
    assert calls["predict_ckpt_path"] is None
    assert calls["setup_stage"] == "test"


def test_resolve_loader_settings_low_ram_profile_disables_worker_prefetch():
    resolved = resolve_loader_settings(
        loader_profile="low_ram",
        accelerator="cuda",
    )

    assert resolved["loader_profile"] == "low_ram"
    assert resolved["num_workers"] == 0
    assert resolved["pin_memory"] is False
    assert resolved["persistent_workers"] is False
    assert resolved["prefetch_factor"] is None


def test_main_resolves_low_ram_loader_profile_for_residue_precomputed(monkeypatch, tmp_path):
    calls = {}

    class _DummyMgr:
        def __init__(self):
            self.go_terms_to_ids = {"GO:0000001": 0}
            self.support_threshold = None

        def ensure_ready(self):
            calls["ensure_ready_called"] = True

        def save_go_terms_to_ids(self, path):
            Path(path).write_text('{"GO:0000001": 0}')

    class _DummyDataModule:
        def __init__(self, **kwargs):
            calls["dataset_kwargs"] = kwargs
            self.mgr = _DummyMgr()
            self.device = kwargs.get("device")

        def setup(self, stage=None):
            calls["setup_stage"] = stage

    class _DummyModel:
        def bind_dataset(self, mgr):
            calls["bound_label_map"] = dict(mgr.go_terms_to_ids)

    class _DummyLightningModule:
        def __init__(self, cfg):
            self.model = _DummyModel()

    class _DummyTrainer:
        def __init__(self, **kwargs):
            calls["trainer_kwargs"] = kwargs

        def fit(self, lightning_module, loader):
            calls["fit_called"] = True

    class _DummyLogger:
        def log_hyperparams(self, cfg):
            calls["logged_hparams"] = True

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
            "trainer": {"accelerator": "cuda"},
            "dataset": {
                "source": "data/benchmarks/profuse-cafa5",
                "format": None,
                "aspect": "MFO",
                "dataset_name": "profuse-cafa5",
                "download_if_missing": False,
                "transform_labels": True,
                "report_stats": False,
                "num_classes": 1,
                "dataset_type": "sequence",
                "loader_profile": "auto",
                "num_workers": None,
                "pin_memory": None,
                "persistent_workers": None,
                "prefetch_factor": None,
            },
            "model": {
                "featuriser": {
                    "cfg": {
                        "precomputed_cfg": {
                            "feature_key": "hf",
                            "level": "residue",
                        }
                    }
                }
            },
            "callbacks": {},
            "logger": {},
            "split_runtime": None,
            "test": False,
        }
    )

    train_module.main.__wrapped__(cfg)

    assert calls["ensure_ready_called"] is True
    assert calls["fit_called"] is True
    assert calls["dataset_kwargs"]["loader_profile"] == "low_ram"
    assert calls["dataset_kwargs"]["num_workers"] == 0
    assert calls["dataset_kwargs"]["pin_memory"] is False
    assert calls["dataset_kwargs"]["persistent_workers"] is False
    assert calls["dataset_kwargs"]["prefetch_factor"] is None


def test_main_saves_loader_featuriser_config_for_inference(monkeypatch, tmp_path):
    calls = {}

    class _DummyMgr:
        go_terms_to_ids = {"GO:0000001": 0}
        support_threshold = None

        def ensure_ready(self):
            pass

        def save_go_terms_to_ids(self, path):
            Path(path).write_text('{"GO:0000001": 0}')

    class _DummyDataModule:
        def __init__(self, **kwargs):
            calls["dataset_kwargs"] = kwargs
            self.mgr = _DummyMgr()
            self.device = kwargs.get("device")

    class _DummyModel:
        def bind_dataset(self, mgr):
            pass

    class _DummyLightningModule:
        def __init__(self, cfg):
            calls["module_cfg"] = cfg
            self.model = _DummyModel()

    class _DummyTrainer:
        def __init__(self, **kwargs):
            pass

        def fit(self, lightning_module, loader):
            pass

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
        types.SimpleNamespace(from_config=lambda cfg: types.SimpleNamespace(log_hyperparams=lambda cfg: None)),
    )
    monkeypatch.setattr(train_module, "BaseCallback", types.SimpleNamespace(from_config=lambda cfg: None))
    monkeypatch.setattr(train_module, "run_runtime_split", lambda *args, **kwargs: None)

    featuriser = {"_target_": "types.SimpleNamespace", "feature_key": "esm1b"}
    cfg = OmegaConf.create(
        {
            "trainer": {"accelerator": "cpu"},
            "dataset": {
                "source": "data/benchmarks/profuse-cafa5",
                "format": None,
                "aspect": "MFO",
                "dataset_name": "profuse-cafa5",
                "num_classes": 1,
                "featurize_in_dataloader": True,
            },
            "model": {"featuriser": featuriser},
            "callbacks": {},
            "logger": {},
            "split_runtime": None,
            "test": False,
        }
    )

    train_module.main.__wrapped__(cfg)

    assert calls["dataset_kwargs"]["input_featuriser"] == types.SimpleNamespace(feature_key="esm1b")
    saved = calls["module_cfg"]
    assert saved.model.featuriser is None
    assert OmegaConf.to_container(saved.dataset.input_featuriser) == featuriser
