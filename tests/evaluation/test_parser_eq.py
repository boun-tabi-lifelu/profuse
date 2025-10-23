# tests/test_parser_equivalence.py
from __future__ import annotations
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple
import numpy as np
import pytest

# ---------- CONFIG: set via env or edit here ----------
OBO_FILE = "data/benchmarks/cafa5/Train/go-basic.obo"
IA_FILE = "data/benchmarks/cafa5/IA.txt"
GT_FILE = "data/benchmarks/cafa5/Train/ground_truth.tsv"
PRED_GLOB = "data/benchmarks/cafa5/Train/preds/*.tsv"

# ---------- Imports ----------
# Old (CAFAEval) implementation
from cafaeval.parser import obo_parser as cafa_obo_parser
from cafaeval.parser import ia_parser as cafa_ia_parser
from cafaeval.graph import Graph as OldGraph
from cafaeval.parser import gt_parser as cafa_gt_parser, pred_parser as cafa_pred_parser  # adjust if your paths differ
from cafaeval.graph import Prediction as OldPrediction, GroundTruth as OldGroundTruth

# New (your implementation)
from profuse.evaluation.goaontology import GOOntology
from profuse.evaluation.myeval import Evaluator, Prediction as NewPrediction, GroundTruth as NewGroundTruth
from profuse.evaluation.records import records_from_profuse, records_from_cafaeval


# ---------- Helpers ----------
NS2ASPECT = {
    "biological_process": "BPO",
    "molecular_function": "MFO",
    "cellular_component": "CCO",
}
ASPECTS = ("MFO", "BPO", "CCO")


import os
import random
from pathlib import Path
import pytest


@pytest.fixture(scope="session")
def go_obo_path():
    p = "data/benchmarks/cafa5/Train/go-basic.obo"
    return Path(p)

@pytest.fixture(scope="session")
def go_ia_path():
    p = os.environ.get("GO_IA")
    return Path(p) if p and Path(p).exists() else None

@pytest.fixture(scope="session")
def cafa_modules():
    """Import CAFAEval modules or skip if unavailable."""
    try:
        from cafaeval.parser import obo_parser as cafa_obo_parser
        from cafaeval.parser import ia_parser as cafa_ia_parser
        from cafaeval.graph import Graph as OldGraph  # noqa: F401 (type marker)
        from cafaeval.parser import gt_parser as cafa_gt_parser, pred_parser as cafa_pred_parser
    except Exception as e:
        pytest.skip(f"cafaeval not installed/accessible: {e}")
    return {
        "obo_parser": cafa_obo_parser,
        "ia_parser": cafa_ia_parser,
        "gt_parser": cafa_gt_parser,
        "pred_parser": cafa_pred_parser,
    }

@pytest.fixture
def sample_cafa5(tmp_path):
    """
    Create CAFA5-like samples in a temp folder:
      ground_truth.tsv: id \t go_id \t aspect
      preds/*.tsv:      id \t go_id \t prob
    """
    base = tmp_path / "data" / "benchmarks" / "cafa5" / "Train"
    pred_dir = base / "preds"
    pred_dir.mkdir(parents=True, exist_ok=True)

    # Small, stable GO sets; present in standard go-basic.obo
    BP =  ["GO:0009987", "GO:0006810", "GO:0006355", "GO:0006950"]
    MF =  ["GO:0005515", "GO:0003824", "GO:0016787", "GO:0000166"]
    CC =  ["GO:0005737", "GO:0005634", "GO:0005886", "GO:0005783"]

    proteins = [f"P{i:05d}" for i in range(1, 4)]

    # Ground truth (3 cols)
    gt_path = base / "ground_truth.tsv"
    rng = random.Random(42)
    with gt_path.open("w", encoding="utf-8") as f:
        for pid in proteins:
            for aspect, terms in (("BPO", BP), ("MFO", MF), ("CCO", CC)):
                k = rng.choice([1, 2])
                for go_id in rng.sample(terms, k):
                    f.write(f"{pid}\t{go_id}\t{aspect}\n")

    # Predictions (3 files, 3 cols)
    rng = random.Random(123)
    pred_files = []
    for m in range(1, 4):
        pf = pred_dir / f"model_{m}.tsv"
        pred_files.append(pf)
        with pf.open("w", encoding="utf-8") as f:
            for pid in proteins:
                for aspect_terms in (BP, MF, CC):
                    for go_id in rng.sample(aspect_terms, rng.randint(2, 4)):
                        prob = rng.uniform(0.2, 0.99)
                        f.write(f"{pid}\t{go_id}\t{prob:.4f}\n")

    return {
        "base": base,
        "gt_file": gt_path,
        "pred_dir": pred_dir,
        "pred_glob": str(pred_dir / "*.tsv"),
        "pred_files": pred_files,
    }
NS2ASPECT = {
    "biological_process": "BPO",
    "molecular_function": "MFO",
    "cellular_component": "CCO",
}
ASPECTS = ("MFO", "BPO", "CCO")


# ------------------------- helpers -------------------------

def _edges_from_old(old_graph) -> Set[Tuple[str, str]]:
    """Edges (child, parent) from CAFA Graph."""
    ids_by_idx = [None] * len(old_graph.terms_dict)
    for go, meta in old_graph.terms_dict.items():
        ids_by_idx[meta["index"]] = go
    edges = set()
    for i, ti in enumerate(old_graph.terms_list):
        child = ids_by_idx[i]
        for j in ti["adj"]:
            parent = ids_by_idx[j]
            edges.add((child, parent))
    return edges

def _edges_from_new(new_adapter) -> Set[Tuple[str, str]]:
    """Edges (child, parent) from GOOntology internal adapter."""
    ids = new_adapter.ids
    edges = set()
    for i, child in enumerate(ids):
        for j in np.where(new_adapter.dag[i])[0]:
            edges.add((child, ids[j]))
    return edges

def _positives_as_sets(M: np.ndarray, idx2term: List[str]) -> List[Set[str]]:
    out = []
    for i in range(M.shape[0]):
        js = np.where(M[i] > 0)[0]
        out.append({idx2term[j] for j in js})
    return out

def _scores_as_maps(M: np.ndarray, idx2term: List[str]) -> List[Dict[str, float]]:
    out = []
    for i in range(M.shape[0]):
        js = np.where(M[i] != 0)[0]
        out.append({idx2term[j]: float(M[i, j]) for j in js})
    return out

def _assert_topo_valid_child_to_parent(order: np.ndarray, dag: np.ndarray):
    """Parents must appear after children in our child->parent orientation (leaves→roots order)."""
    pos = {int(k): int(i) for i, k in enumerate(order)}
    print(order, dag)
    N = dag.shape[0]
    for i in range(N):
        for j in np.where(dag[i])[0]:
            assert pos[i] < pos[j], f"Topological order invalid: child {i} not before parent {j}"

def _require_files(*paths: Path):
    missing = [str(p) for p in paths if isinstance(p, Path) and not p.exists()]
    if missing:
        pytest.skip(f"Missing required test files: {missing}")

def _records_by_uid(records) -> Dict[str, object]:
    return {r.uid: r for r in records}


def _ann_set(rec) -> set[str]:
    return {ann.term_id for ann in rec.go_annotations}


def _pred_map(rec) -> Dict[str, float]:
    return {k.split("pred:")[1]: float(v) for k, v in rec.metadata.items() if k.startswith("pred:")}

# ------------------------- tests -------------------------

def test_ontology_equivalence(go_obo_path, go_ia_path, cafa_modules):
    _require_files(go_obo_path)

    # OLD ontologies
    old_per_ns = cafa_modules["obo_parser"](
        str(go_obo_path), valid_rel=("is_a", "part_of"),
        ia_file=str(go_ia_path) if go_ia_path else None,
        orphans=True,
    )

    # NEW ontologies
    go = GOOntology(valid_rel=("is_a","part_of"), allow_orphans=True).load(
        obo_file=go_obo_path, ia_file=go_ia_path
    )

    for ns, old_g in old_per_ns.items():
        aspect = NS2ASPECT[ns]
        assert go.has_aspect(aspect), f"New ontology missing aspect {aspect}"
        new_o = go._ont[aspect]  # internal adapter (OK in tests)

        # canonical term sets identical
        old_terms = set(old_g.terms_dict.keys())
        new_terms = set(new_o.ids)
        assert old_terms == new_terms, f"[{aspect}] term set mismatch: old-only={len(old_terms-new_terms)}, new-only={len(new_terms-old_terms)}"

        # alt-id mappings identical
        for alt, prims in old_g.terms_dict_alt.items():
            assert alt in new_o.alt_to_ids, f"Missing alt id in new: {alt}"
            assert set(new_o.alt_to_ids[alt]) == set(prims), f"Alt map differs for {alt}"

        # edge sets identical
        e_old = _edges_from_old(old_g)
        e_new = _edges_from_new(new_o)
        assert e_old == e_new, f"[{aspect}] edge set differs: old-only={len(e_old-e_new)}, new-only={len(e_new-e_old)}"

        # topo consistency
        _assert_topo_valid_child_to_parent(new_o.order, new_o.dag)
        


def test_gt_equivalence_after_propagation(go_obo_path, cafa_modules, sample_cafa5):
    old_per_ns = cafa_modules["obo_parser"](str(go_obo_path), valid_rel=("is_a","part_of"),
                                            ia_file=None, orphans=True)
    old_gts = cafa_modules["gt_parser"](str(sample_cafa5["gt_file"]), old_per_ns)

    ev = Evaluator(
        gt_file=sample_cafa5["gt_file"],
        predictions=sample_cafa5["pred_files"][0],
        obo_file=go_obo_path,
        ia_file=None,
        valid_rel=("is_a","part_of"),
        allow_orphans=True,
        propagate_mode="max",
        exclude_generic=False,
    )
    new_gts = ev.ground_truth

    for ns, old_gt in old_gts.items():
        aspect = NS2ASPECT[ns]
        assert aspect in new_gts
        new_gt = new_gts[aspect]    

        # old idx->term (CAFA)
        idx2_old = [None] * len(old_per_ns[ns].terms_dict)
        for go_id, meta in old_per_ns[ns].terms_dict.items():
            idx2_old[meta["index"]] = go_id

        # new idx->term (topo)
        idx2_new = ev._label_space_terms[aspect]

        common = sorted(set(idx2_old) & set(idx2_new))
        pos_old = {t: i for i, t in enumerate(idx2_old)}
        pos_new = {t: i for i, t in enumerate(idx2_new)}
        A_old = (old_gt.matrix[:, [pos_old[t] for t in common]] > 0)
        A_new = (new_gt.propagated_matrix[:, [pos_new[t] for t in common]] > 0)

        S_old = _positives_as_sets(A_old, common)
        S_new = _positives_as_sets(A_new, common)

        for pid in (set(old_gt.ids) & set(new_gt.ids)):
            assert S_old[old_gt.ids[pid]] == S_new[new_gt.ids[pid]], f"[{aspect}] mismatch for {pid}"


def test_prediction_equivalence_after_propagation(go_obo_path, cafa_modules, sample_cafa5):
    pred_files = sample_cafa5["pred_files"]

    old_per_ns = cafa_modules["obo_parser"](str(go_obo_path), valid_rel=("is_a","part_of"),
                                            ia_file=None, orphans=True)
    old_gts = cafa_modules["gt_parser"](str(sample_cafa5["gt_file"]), old_per_ns)

    ev = Evaluator(
        gt_file=sample_cafa5["gt_file"],
        predictions=pred_files,
        obo_file=go_obo_path,
        ia_file=None,
        valid_rel=("is_a","part_of"),
        allow_orphans=True,
        propagate_mode="max",
        exclude_generic=False,
    )

    for pred_path in pred_files:
        old_preds = cafa_modules["pred_parser"](str(pred_path), old_per_ns, old_gts, prop_mode="max")
        new_preds = ev.parse_predictions(pred_path)

        for ns, old_pred in old_preds.items():
            aspect = NS2ASPECT[ns]
            if aspect not in new_preds:
                continue
            new_pred = new_preds[aspect]

            idx2_old = [None] * len(old_per_ns[ns].terms_dict)
            for go_id, meta in old_per_ns[ns].terms_dict.items():
                idx2_old[meta["index"]] = go_id
            idx2_new = ev._label_space_terms[aspect]

            common_terms = sorted(set(idx2_old) & set(idx2_new))
            if not common_terms:
                continue

    

            common = sorted(set(idx2_old) & set(idx2_new))
            pos_old = {t: i for i, t in enumerate(idx2_old)}
            pos_new = {t: i for i, t in enumerate(idx2_new)}

            for pid in (set(old_pred.ids) & set(new_pred.ids)):
                i_old = old_pred.ids[pid]
                i_new = new_pred.ids[pid]
                for t in common:
                    v_old = float(old_pred.matrix[i_old, pos_old[t]])
                    v_new = float(new_pred.propagated_matrix[i_new, pos_new[t]])
                    assert np.isclose(v_old, v_new, atol=1e-9, rtol=0), f"[{aspect}] pid={pid} term={t}"



# TODO: fix this test
def test_records_equivalence(go_obo_path, sample_cafa5, cafa_modules):
    # ---------- OLD (CAFAEval) ----------
    old_per_ns = cafa_modules["obo_parser"](str(go_obo_path), valid_rel=("is_a", "part_of"),
                                            ia_file=None, orphans=True)
    old_gts = cafa_modules["gt_parser"](str(sample_cafa5["gt_file"]), old_per_ns)
    # pick one prediction file for a clean comparison
    old_preds = cafa_modules["pred_parser"](str(sample_cafa5["pred_files"][0]),
                                            old_per_ns, old_gts, prop_mode="max")
    recs_old = records_from_cafaeval(old_per_ns, old_gts, old_preds)
    by_uid_old = _records_by_uid(recs_old)

    # ---------- NEW (Profuse/GOOntology) ----------
    ev = Evaluator(
        gt_file=sample_cafa5["gt_file"],
        predictions=sample_cafa5["pred_files"][0],
        obo_file=go_obo_path,
        ia_file=None,
        valid_rel=("is_a", "part_of"),
        allow_orphans=True,
        propagate_mode="max",
        exclude_generic=False,
    )
    new_preds = ev.parse_predictions(sample_cafa5["pred_files"][0])
    # label space terms in topo order per aspect
    label_terms = ev._label_space_terms
    recs_original = records_from_profuse(ev.ground_truth, new_preds, label_terms, which_matrix="original")
    recs_new = records_from_profuse(ev.ground_truth, new_preds, label_terms, which_matrix="propagated")
    by_uid_new = _records_by_uid(recs_new)
    by_uid_original = _records_by_uid(recs_original)
    # ---------- Compare (order-agnostic, by GO IDs) ----------
    common_uids = set(by_uid_old.keys()) & set(by_uid_new.keys())
    assert common_uids, "No common proteins"

    for uid in sorted(common_uids):
        ro = by_uid_old[uid]
        rn = by_uid_new[uid]
        ro_original = by_uid_original[uid]
        # Compare propagated GO sets
        so = _ann_set(ro)
        sn = _ann_set(rn)
        assert so == sn, f"GT mismatch for {uid}: Δ={len(so ^ sn)}"
        

        # Compare prediction maps (nonzero scores) with tolerance
        mo = _pred_map(ro)
        mn = _pred_map(rn)
        mo_original = _pred_map(ro_original)

        # Compare on intersection; if you want strict equality, also assert keys equal
        common_terms = set(mo.keys()) & set(mn.keys())
        for t in common_terms:
            assert np.isclose(mo[t], mn[t], atol=1e-9, rtol=0), f"Pred mismatch {uid} {t}: {mo[t]} vs {mn[t]}"
        # Optionally enforce no extras:
        assert set(mo.keys()) == set(mn.keys()), f"Pred term set mismatch for {uid}: old-only={set(mo)-set(mn)}, new-only={set(mn)-set(mo)}"
