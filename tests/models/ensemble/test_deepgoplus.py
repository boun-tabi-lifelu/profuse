"""
Tests for the DeepGOPlus ensemble (multi-kernel CNN + BLASTp).

The blend under test is ``S = alpha * S_blastp + (1 - alpha) * S_cnn`` with no
renormalisation, so these use two file-prediction members (cheap, no checkpoints)
to pin the arithmetic exactly, plus a preset-builder test that fabricates a
Hydra/Lightning run directory the way
``tests/models/test_model_construction_parity_integration.py`` does.
"""

import json
from unittest.mock import patch

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from profuse.data.dataset import ProteinRecord
from profuse.models.base_model import BaseModel
from profuse.models.ensemble.base import (
    BaselineEnsembleMember,
    BatchLocalLabelSpace,
    FilePredictionEnsembleMember,
    GlobalFixedLabelSpace,
    MaxCombiner,
    NeuralEnsembleMember,
    WeightedSumCombiner,
)
from profuse.models.ensemble.deepgoplus import (
    DEFAULT_ALPHA,
    DeepGOPlusEnsemble,
    DeepGOPlusEnsemblePresetConfig,
    DeviceSafeFixedLabelSpace,
    _build_blast_member,
    build_deepgoplus_ensemble,
    resolve_default_alpha,
)
from profuse.models.hub import MODEL_REGISTRY, ensure_model_registered
from profuse.models.schema.inputs import BatchProteinInput

pytestmark = pytest.mark.unit

LABEL_MAP = {"GO:0001": 0, "GO:0002": 1}


def _write_csv(path, rows):
    lines = ["protein_id,go_term_id,score"]
    lines += [f"{p},{go},{s}" for p, go, s in rows]
    path.write_text("\n".join(lines) + "\n")
    return str(path)


@pytest.fixture
def member_csvs(tmp_path):
    """CNN scores both proteins; BLASTp has no hit at all for P2."""
    cnn = _write_csv(
        tmp_path / "cnn.csv",
        [("P1", "GO:0001", 0.8), ("P1", "GO:0002", 0.4), ("P2", "GO:0001", 0.6)],
    )
    blast = _write_csv(
        tmp_path / "blast.csv",
        [("P1", "GO:0001", 1.0), ("P1", "GO:0002", 0.2)],
    )
    return cnn, blast


def _ensemble(member_csvs, *, alpha=0.6, label_space=None, **kwargs):
    cnn, blast = member_csvs
    return DeepGOPlusEnsemble(
        members=[
            FilePredictionEnsembleMember("cnn", cnn),
            FilePredictionEnsembleMember("blastp", blast),
        ],
        label_space=label_space or GlobalFixedLabelSpace(LABEL_MAP),
        alpha=alpha,
        **kwargs,
    )


def _batch(protein_ids=("P1", "P2"), labels=None):
    return BatchProteinInput(
        protein_ids=list(protein_ids),
        sequences=["A" * 10 for _ in protein_ids],
        labels=labels,
    )


# ---------------------------------------------------------------- alpha blend


def test_alpha_blend_is_not_renormalised(member_csvs):
    alpha = 0.6
    out = _ensemble(member_csvs, alpha=alpha)(_batch())

    expected = torch.tensor(
        [
            [alpha * 1.0 + (1 - alpha) * 0.8, alpha * 0.2 + (1 - alpha) * 0.4],
            [alpha * 0.0 + (1 - alpha) * 0.6, 0.0],
        ]
    )
    assert out.shape == (2, 2)
    assert torch.allclose(out, expected, atol=1e-6)


def test_protein_without_blast_hits_falls_back_to_scaled_cnn(member_csvs):
    """DeepGOPlus does not renormalise, so P2 keeps only (1 - alpha) * S_cnn."""
    alpha = 0.6
    out = _ensemble(member_csvs, alpha=alpha)(_batch(["P2"]))
    assert out[0, 0].item() == pytest.approx((1 - alpha) * 0.6, abs=1e-6)
    assert out[0, 1].item() == pytest.approx(0.0, abs=1e-6)


def test_alpha_setter_updates_resolver_and_member_weights(member_csvs):
    model = _ensemble(member_csvs, alpha=0.6)
    model.alpha = 0.2

    assert model.alpha == 0.2
    assert model._weight_resolver.alpha_map == {"blastp": 0.2, "cnn": 0.8}
    assert [m.weight for m in model.members] == [0.8, 0.2]

    out = model(_batch(["P1"]))
    assert out[0, 0].item() == pytest.approx(0.2 * 1.0 + 0.8 * 0.8, abs=1e-6)


@pytest.mark.parametrize("alpha", [-0.01, 1.5])
def test_alpha_out_of_range_rejected(member_csvs, alpha):
    with pytest.raises(ValueError, match=r"alpha must lie in \[0, 1\]"):
        _ensemble(member_csvs, alpha=alpha)

    model = _ensemble(member_csvs)
    with pytest.raises(ValueError, match=r"alpha must lie in \[0, 1\]"):
        model.alpha = alpha


def test_default_alpha_resolves_per_aspect(member_csvs):
    model = _ensemble(member_csvs, alpha=None, aspect="MFO")
    assert model.alpha == resolve_default_alpha("MFO") == DEFAULT_ALPHA
    assert _ensemble(member_csvs, alpha=None, aspect=None).alpha == DEFAULT_ALPHA


# ------------------------------------------------------------------- combiner


def test_supplied_weighted_combiner_gets_alpha_injected(member_csvs):
    """A hydra-supplied WeightedSumCombiner must stop normalising and honour alpha."""
    combiner = WeightedSumCombiner(normalize_weights=True, ignore_missing=False)
    model = _ensemble(member_csvs, alpha=0.7, combiner=combiner)

    assert model.combiner is combiner
    assert combiner.normalize_weights is False
    assert combiner.weight_resolver is model._weight_resolver

    out = model(_batch(["P1"]))
    assert out[0, 0].item() == pytest.approx(0.7 * 1.0 + 0.3 * 0.8, abs=1e-6)


def test_combiner_alpha_is_adopted_when_alpha_not_given(member_csvs):
    """One source of truth: without an explicit alpha, the combiner's wins."""
    from profuse.models.ensemble.base import AlphaWeightResolver

    resolver = AlphaWeightResolver({"blastp": 0.25, "cnn": 0.75})
    combiner = WeightedSumCombiner(weight_resolver=resolver)
    model = _ensemble(member_csvs, alpha=None, combiner=combiner)

    assert model.alpha == 0.25
    assert model._weight_resolver is resolver
    out = model(_batch(["P1"]))
    assert out[0, 0].item() == pytest.approx(0.25 * 1.0 + 0.75 * 0.8, abs=1e-6)


def test_explicit_alpha_overrides_combiner_alpha_map(member_csvs):
    from profuse.models.ensemble.base import AlphaWeightResolver

    combiner = WeightedSumCombiner(
        weight_resolver=AlphaWeightResolver({"blastp": 0.25, "cnn": 0.75})
    )
    model = _ensemble(member_csvs, alpha=0.9, combiner=combiner)

    assert model.alpha == 0.9
    alpha_map = combiner.weight_resolver.alpha_map
    assert alpha_map["blastp"] == pytest.approx(0.9)
    assert alpha_map["cnn"] == pytest.approx(0.1)


def test_non_weighted_combiner_used_verbatim(member_csvs):
    """MaxCombiner ignores weights entirely; alpha must not silently appear to work."""
    model = _ensemble(member_csvs, alpha=0.6, combiner=MaxCombiner())
    out = model(_batch(["P1"]))
    assert out[0, 0].item() == pytest.approx(1.0, abs=1e-6)  # max(1.0, 0.8)


def test_missing_member_name_warns(member_csvs, caplog):
    cnn, blast = member_csvs
    with caplog.at_level("WARNING"):
        DeepGOPlusEnsemble(
            members=[
                FilePredictionEnsembleMember("cnn", cnn),
                FilePredictionEnsembleMember("diamond", blast),
            ],
            label_space=GlobalFixedLabelSpace(LABEL_MAP),
        )
    assert "no member named 'blastp'" in caplog.text


# ---------------------------------------------------------------- label space


def test_device_safe_label_space_matches_base_bit_for_bit():
    """The CPU-scatter subclass must change only *where* the loop runs, not the result."""
    from profuse.models.ensemble.base import MemberPrediction

    rng = np.random.default_rng(0)
    label_map = {f"GO:{i:07d}": i for i in range(50)}
    ids = [f"P{i}" for i in range(5)]
    triples = [
        MemberPrediction(ids[rng.integers(5)], f"GO:{rng.integers(60):07d}", float(rng.random()))
        for _ in range(400)
    ]  # includes unknown terms (index >= 50) and duplicate (protein, term) pairs
    base = GlobalFixedLabelSpace(label_map).map_triples_to_tensor(triples, ids, torch.device("cpu"))
    safe = DeviceSafeFixedLabelSpace(label_map).map_triples_to_tensor(triples, ids, torch.device("cpu"))
    assert torch.equal(base, safe)
    assert base.count_nonzero() > 0


def test_label_map_builds_fixed_label_space(member_csvs, tmp_path):
    path = tmp_path / "label_map.json"
    path.write_text(json.dumps(LABEL_MAP))

    cnn, blast = member_csvs
    model = DeepGOPlusEnsemble(
        members=[
            FilePredictionEnsembleMember("cnn", cnn),
            FilePredictionEnsembleMember("blastp", blast),
        ],
        label_map=str(path),
    )
    assert isinstance(model.label_space, DeviceSafeFixedLabelSpace)
    assert model.label_space.label_map == LABEL_MAP


# ------------------------------------------------------------------ tune_alpha


def test_tune_alpha_prefers_the_accurate_member(tmp_path):
    """CNN is wrong on both proteins, BLASTp is right, so alpha must go high."""
    cnn = _write_csv(tmp_path / "cnn.csv", [("P1", "GO:0002", 0.9), ("P2", "GO:0001", 0.9)])
    blast = _write_csv(tmp_path / "blast.csv", [("P1", "GO:0001", 0.9), ("P2", "GO:0002", 0.9)])
    model = _ensemble((cnn, blast), alpha=0.5)

    loader = [_batch(labels=torch.tensor([[1.0, 0.0], [0.0, 1.0]]))]
    best_alpha, best_fmax, history = model.tune_alpha(loader, grid=np.arange(0, 1.01, 0.1))

    assert best_alpha > 0.5
    assert best_fmax == pytest.approx(1.0, abs=1e-6)
    assert model.alpha == best_alpha
    assert list(history.columns) == ["alpha", "fmax"]
    assert len(history) == 11


def test_tune_alpha_prefers_the_cnn_when_blast_is_wrong(tmp_path):
    cnn = _write_csv(tmp_path / "cnn.csv", [("P1", "GO:0001", 0.9), ("P2", "GO:0002", 0.9)])
    blast = _write_csv(tmp_path / "blast.csv", [("P1", "GO:0002", 0.9), ("P2", "GO:0001", 0.9)])
    model = _ensemble((cnn, blast), alpha=0.5)

    loader = [_batch(labels=torch.tensor([[1.0, 0.0], [0.0, 1.0]]))]
    best_alpha, _, _ = model.tune_alpha(loader, grid=np.arange(0, 1.01, 0.1))
    assert best_alpha < 0.5


def test_tune_alpha_requires_a_fixed_label_space(member_csvs):
    model = _ensemble(member_csvs, label_space=BatchLocalLabelSpace())
    loader = [_batch(labels=torch.zeros(2, 2))]
    with pytest.raises(ValueError, match="GlobalFixedLabelSpace"):
        model.tune_alpha(loader)


def test_tune_alpha_rejects_empty_grid(member_csvs):
    model = _ensemble(member_csvs)
    with pytest.raises(ValueError, match="empty"):
        model.tune_alpha([_batch(labels=torch.zeros(2, 2))], grid=[])


# -------------------------------------------------------------- preset builder


def _cnn_run_dir(tmp_path, num_classes=2):
    """Fabricate a Hydra/Lightning run dir holding a tiny trained CNN."""
    model_cfg = OmegaConf.create(
        {
            "model": {
                "_target_": "profuse.models.base_model.BaseModel",
                "protein_encoder": {
                    "_target_": "profuse.models.encoders.sequence.cnn.ProteinCNNEncoder",
                    "in_channels": 23,
                    "nb_filters": 4,
                    "min_kernel": 2,
                    "max_kernel": 4,
                    "step": 2,
                },
                "pooling": None,
                "go_encoder": None,
                "fusion": None,
                "task_transform": None,
                "heads": {
                    "_target_": "profuse.models.prediction_heads.classifier.FunctionPredictionHead",
                    "output_dim": num_classes,
                    "hidden_dims": [2],
                    "dropout": 0.0,
                },
                "featuriser": {
                    "_target_": "profuse.features.featurizer.ProteinFeaturizer",
                    "cfg": {
                        "_target_": "profuse.features.featurizer.ProteinFeaturizerConfig",
                        "mode": "sequence",
                        "seq_cfg": {
                            "_target_": "profuse.features.featurizer.SequenceConfig",
                            "amino_acid_one_hot": True,
                            "max_seq_len": 64,
                            "use_positional_encoding": False,
                        },
                    },
                },
            }
        }
    )
    model = BaseModel.create(config=model_cfg.model)
    run_dir = tmp_path / "cnn_run"
    (run_dir / ".hydra").mkdir(parents=True)
    torch.save(
        {"state_dict": {f"model.{k}": v for k, v in model.state_dict().items()}},
        run_dir / "best_model.ckpt",
    )
    OmegaConf.save(model_cfg, run_dir / ".hydra" / "config.yaml")
    return str(run_dir)


@pytest.fixture
def preset(tmp_path):
    label_map_path = tmp_path / "label_map.json"
    label_map_path.write_text(json.dumps(LABEL_MAP))
    blast_csv = _write_csv(tmp_path / "blast.csv", [("P1", "GO:0001", 1.0)])
    return DeepGOPlusEnsemblePresetConfig(
        cnn_checkpoint_dir=_cnn_run_dir(tmp_path),
        label_map=str(label_map_path),
        aspect="MFO",
        blast_predictions_csv=blast_csv,
    )


def test_preset_builder_wires_cnn_and_file_blast(preset):
    model = build_deepgoplus_ensemble(preset)

    assert isinstance(model.members[0], NeuralEnsembleMember)
    assert isinstance(model.members[1], FilePredictionEnsembleMember)
    assert model.alpha == DEFAULT_ALPHA
    assert [m.weight for m in model.members] == [1 - DEFAULT_ALPHA, DEFAULT_ALPHA]
    assert isinstance(model.label_space, DeviceSafeFixedLabelSpace)

    out = model(_batch(["P1"]))
    assert out.shape == (1, 2)
    # BLASTp contributes alpha * 1.0 to GO:0001 on top of the CNN's share.
    assert out[0, 0].item() > DEFAULT_ALPHA


def test_preset_builder_wires_live_blastp(tmp_path):
    import pickle

    work_dir = tmp_path / "blastdb"
    work_dir.mkdir()
    with open(work_dir / "train_records.pkl", "wb") as f:
        pickle.dump({"T1": ProteinRecord(uid="T1", sequence="AAA")}, f)

    cfg = DeepGOPlusEnsemblePresetConfig(
        cnn_checkpoint_dir="unused",
        label_map=LABEL_MAP,
        blast_work_dir=str(work_dir),
    )
    with patch("profuse.models.baselines.blast.check_executable", return_value="blastp"):
        member, source = _build_blast_member(cfg, weight=0.55)

    assert isinstance(member, BaselineEnsembleMember)
    assert source == str(work_dir)
    assert member.baseline.scoring_scheme_name == "bitscore"
    assert member.baseline.k == 500
    assert member.baseline.train_records  # loaded eagerly


def test_live_blastp_without_train_records_fails_early(tmp_path):
    cfg = DeepGOPlusEnsemblePresetConfig(
        cnn_checkpoint_dir="unused",
        label_map=LABEL_MAP,
        blast_work_dir=str(tmp_path / "empty"),
    )
    with patch("profuse.models.baselines.blast.check_executable", return_value="blastp"):
        with pytest.raises(FileNotFoundError, match="train_records"):
            _build_blast_member(cfg, weight=0.55)


@pytest.mark.parametrize(
    "overrides",
    [
        {},  # neither source
        {"blast_predictions_csv": "a.csv", "blast_work_dir": "wd"},  # both sources
    ],
)
def test_preset_requires_exactly_one_blast_source(overrides):
    cfg = DeepGOPlusEnsemblePresetConfig(
        cnn_checkpoint_dir="unused", label_map=LABEL_MAP, **overrides
    )
    with pytest.raises(ValueError, match="exactly one of"):
        cfg.validate()


def test_preset_requires_cnn_checkpoint_dir():
    cfg = DeepGOPlusEnsemblePresetConfig(
        label_map=LABEL_MAP, blast_predictions_csv="a.csv"
    )
    with pytest.raises(ValueError, match="cnn_checkpoint_dir"):
        cfg.validate()


# ----------------------------------------------------------------- hub / registry


def test_registry_lazily_resolves_the_key():
    ensure_model_registered("deepgoplus_ensemble")
    assert MODEL_REGISTRY["deepgoplus_ensemble"] is DeepGOPlusEnsemble


def test_preset_config_roundtrip_reproduces_logits(preset):
    model = build_deepgoplus_ensemble(preset)
    batch = _batch(["P1"])
    before = model(batch)

    cfg = model.to_config_dict()
    assert cfg["model_key"] == "deepgoplus_ensemble"
    assert cfg["kind"] == "preset"
    assert cfg["alpha"] == model.alpha

    restored = DeepGOPlusEnsemble.from_config_dict(cfg)
    assert isinstance(restored, DeepGOPlusEnsemble)
    assert restored.alpha == model.alpha
    assert torch.allclose(before, restored(batch), atol=1e-6)


def test_tuned_alpha_survives_serialization(preset):
    model = build_deepgoplus_ensemble(preset)
    model.alpha = 0.33
    restored = DeepGOPlusEnsemble.from_config_dict(model.to_config_dict())
    assert restored.alpha == pytest.approx(0.33)


def test_save_pretrained_writes_config_and_label_map(preset, tmp_path):
    model = build_deepgoplus_ensemble(preset)
    out_dir = tmp_path / "hf"
    model.save_pretrained(str(out_dir))

    cfg = json.loads((out_dir / "config.json").read_text())
    assert cfg["model_key"] == "deepgoplus_ensemble"
    assert json.loads((out_dir / "label_map.json").read_text()) == LABEL_MAP
