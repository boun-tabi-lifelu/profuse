"""Tests for the GO-hierarchy max constraint (model MCM + MCLoss objective)."""

from types import SimpleNamespace

import pytest
import torch

from profuse.data.goontology import GOOntology
from profuse.models.base_model import BaseModel
from profuse.models.encoders.base import PrecomputedProteinEncoder
from profuse.models.hierarchy import (
    HierarchyMaxConstraint,
    build_descendant_edges,
    max_over_descendants,
)
from profuse.models.losses.hierarchy import MaxConstraintLoss
from profuse.models.prediction_heads.classifier import FunctionPredictionHead
from profuse.models.schema.inputs import BatchProteinInput

# root <- a, root <- b, a <- c (is_a), b <- c (part_of), c <- d
OBO = """format-version: 1.2

[Term]
id: GO:0000001
name: root
namespace: molecular_function

[Term]
id: GO:0000002
name: a
namespace: molecular_function
is_a: GO:0000001 ! root

[Term]
id: GO:0000003
name: b
namespace: molecular_function
is_a: GO:0000001 ! root

[Term]
id: GO:0000004
name: c
namespace: molecular_function
is_a: GO:0000002 ! a
relationship: part_of GO:0000003 ! b

[Term]
id: GO:0000005
name: d
namespace: molecular_function
is_a: GO:0000004 ! c
"""

LABEL2ID = {"GO:0000002": 0, "GO:0000003": 1, "GO:0000004": 2, "GO:0000005": 3, "GO:0000001": 4}


@pytest.fixture
def obo_path(tmp_path):
    path = tmp_path / "toy.obo"
    path.write_text(OBO)
    return path


@pytest.fixture
def edges(obo_path):
    return build_descendant_edges(LABEL2ID, GOOntology().load(obo_file=obo_path))


def child_matrix(anc, desc, num_labels):
    """SPROF-GO's CM: CM[i, j] = 1 if j is i or a descendant of i."""
    cm = torch.eye(num_labels)
    cm[anc, desc] = 1.0
    return cm


def sprof_go_mcm(probs, cm):
    return torch.max(probs.unsqueeze(1) * cm.unsqueeze(0), dim=-1)[0]


def sprof_go_mcloss_output(probs, cm, y):
    a = (1 - y) * torch.max(probs.unsqueeze(1) * cm.unsqueeze(0), dim=-1)[0]
    b = y * torch.max(probs.unsqueeze(1) * (cm.unsqueeze(0) * y.unsqueeze(1)), dim=-1)[0]
    return a + b


def test_descendant_edges_follow_is_a_and_part_of(edges):
    pairs = set(zip(edges[0].tolist(), edges[1].tolist()))
    a, b, c, d, root = range(5)
    assert pairs == {
        (root, a), (root, b), (root, c), (root, d),
        (a, c), (a, d), (b, c), (b, d), (c, d),
    }


def test_descendant_edges_skip_labels_outside_vocabulary(obo_path):
    label2id = {"GO:0000002": 0, "GO:0000005": 1}  # a, d; c is not a label
    anc, desc = build_descendant_edges(label2id, GOOntology().load(obo_file=obo_path))
    assert list(zip(anc.tolist(), desc.tolist())) == [(0, 1)]


def test_max_over_descendants_matches_sprof_go(edges):
    torch.manual_seed(0)
    logits = torch.randn(6, 5)
    labels = torch.tensor([
        [1, 1, 1, 1, 1],
        [1, 0, 0, 0, 1],
        [0, 1, 0, 0, 1],
        [1, 1, 1, 0, 1],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 1],
    ], dtype=torch.float)
    cm = child_matrix(*edges, 5)
    probs = torch.sigmoid(logits)

    mcm = torch.sigmoid(max_over_descendants(logits, *edges))
    assert torch.allclose(mcm, sprof_go_mcm(probs, cm), atol=1e-6)

    mcloss = torch.sigmoid(max_over_descendants(logits, *edges, positive=labels))
    assert torch.allclose(mcloss, sprof_go_mcloss_output(probs, cm, labels), atol=1e-6)


def test_max_over_descendants_is_hierarchy_consistent_and_idempotent(edges):
    logits = torch.randn(4, 5)
    out = max_over_descendants(logits, *edges)
    anc, desc = edges
    assert torch.all(out[:, anc] >= out[:, desc])
    assert torch.equal(max_over_descendants(out, *edges), out)


def test_max_over_descendants_gradient_reaches_argmax_only(edges):
    a, b, c, d, root = range(5)
    logits = torch.tensor([[0.0, 0.0, 0.0, 5.0, 0.0]], requires_grad=True)
    max_over_descendants(logits, *edges)[0, root].backward()
    expected = torch.zeros(1, 5)
    expected[0, d] = 1.0
    assert torch.equal(logits.grad, expected)


def test_constraint_state_dict_round_trip(obo_path, edges):
    manager = SimpleNamespace(go_obo_path=obo_path)
    bound = HierarchyMaxConstraint()
    bound.bind_dataset(manager, LABEL2ID)

    loaded = HierarchyMaxConstraint()
    loaded.load_state_dict(bound.state_dict())
    assert loaded.is_bound
    logits = torch.randn(3, 5)
    assert torch.equal(loaded(logits), bound(logits))
    # A loaded hierarchy is kept even when no OBO is available at bind time.
    loaded.bind_dataset(SimpleNamespace(go_obo_path=None), LABEL2ID)
    assert torch.equal(loaded.ancestor_index, bound.ancestor_index)


def test_constraint_requires_binding():
    with pytest.raises(RuntimeError, match="no label hierarchy"):
        HierarchyMaxConstraint()(torch.randn(2, 5))


def test_base_model_applies_constraint_in_eval_only(obo_path):
    torch.manual_seed(0)
    model = BaseModel(
        protein_encoder=PrecomputedProteinEncoder(feature_key="x", output_dim=8),
        pooling=None,
        heads=FunctionPredictionHead(input_dim=8, output_dim=5, hidden_dims=[]),
        hierarchy_constraint=HierarchyMaxConstraint(),
    )
    model.bind_dataset(SimpleNamespace(go_terms_to_ids=LABEL2ID, go_obo_path=obo_path))
    batch = BatchProteinInput(protein_ids=["p1", "p2"], features={"x": torch.randn(2, 8)})

    model.train()
    raw = model(batch).logits
    model.eval()
    constrained = model(batch).logits
    constraint = model.hierarchy_constraint
    expected = max_over_descendants(raw, constraint.ancestor_index, constraint.descendant_index)
    assert torch.allclose(constrained, expected)
    assert not torch.allclose(constrained, raw)


def test_mcloss_matches_sprof_go_bce(obo_path, edges):
    torch.manual_seed(0)
    loss_fn = MaxConstraintLoss(num_classes=5)
    loss_fn.bind_dataset(SimpleNamespace(go_obo_path=obo_path), LABEL2ID)
    logits = torch.randn(4, 5)
    labels = torch.tensor([
        [1, 0, 0, 0, 1],
        [1, 1, 1, 1, 1],
        [0, 0, 0, 0, 0],
        [0, 1, 0, 0, 1],
    ], dtype=torch.float)
    cm = child_matrix(*edges, 5)
    probs = torch.sigmoid(logits)

    loss_fn.train()
    expected = torch.nn.functional.binary_cross_entropy(sprof_go_mcloss_output(probs, cm, labels), labels)
    assert torch.allclose(loss_fn(logits, labels), expected, atol=1e-5)

    loss_fn.eval()
    expected = torch.nn.functional.binary_cross_entropy(sprof_go_mcm(probs, cm), labels)
    assert torch.allclose(loss_fn(logits, labels), expected, atol=1e-5)


def test_mcloss_checks_label_space(obo_path):
    loss_fn = MaxConstraintLoss(num_classes=3)
    with pytest.raises(ValueError, match="num_classes=3"):
        loss_fn.bind_dataset(SimpleNamespace(go_obo_path=obo_path), LABEL2ID)


def test_mcloss_is_not_saved_in_state_dict():
    assert MaxConstraintLoss(num_classes=5).state_dict() == {}
