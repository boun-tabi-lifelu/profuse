# tests/test_go_equivalence.py
from __future__ import annotations
from typing import Dict, Tuple, Iterable, Optional, Set
import numpy as np

# Old implementation
from cafaeval.graph import Graph as OldGraph
# If you still have your old string-based obo parser:
# from your_old_module import obo_parser as old_obo_parser

# New implementation
from profuse.evaluation.goaontology import GOOntology, _OntologyNS  # _OntologyNS is internal; used only for checks

Array = np.ndarray

# -------------------------- core comparison --------------------------

def _aligned_adjacency(
    ids: Iterable[str],
    edges_child_parent: Set[Tuple[str, str]],
) -> Array:
    """Build a boolean child->parent adjacency for the given `ids` order using provided edges."""
    id_list = list(ids)
    pos = {g: i for i, g in enumerate(id_list)}
    N = len(id_list)
    A = np.zeros((N, N), dtype=bool)
    for c, p in edges_child_parent:
        ic = pos.get(c)
        ip = pos.get(p)
        if ic is not None and ip is not None:
            A[ic, ip] = True
    return A

def _edges_from_old(old: OldGraph) -> Set[Tuple[str, str]]:
    """Edges as (child, parent) GO IDs from old CAFA Graph."""
    # old.terms_list[i]['adj'] holds parents indices
    ids_by_idx = [t['id'] if 'id' in t else None for t in old.terms_list]
    # terms_list was created mirroring terms_dict order; we can reconstruct IDs:
    if any(_id is None for _id in ids_by_idx):
        # fallback: invert terms_dict index map
        ids_by_idx = [None] * len(old.terms_dict)
        for go, meta in old.terms_dict.items():
            ids_by_idx[meta['index']] = go

    edges = set()
    for i, ti in enumerate(old.terms_list):
        child = ids_by_idx[i]
        for j in ti['adj']:  # parents indices
            parent = ids_by_idx[j]
            edges.add((child, parent))
    return edges

def _edges_from_new(new: _OntologyNS) -> Set[Tuple[str, str]]:
    ids = new.ids
    edges = set()
    for i, child in enumerate(ids):
        parents = np.where(new.dag[i])[0]
        for j in parents:
            edges.add((child, ids[j]))
    return edges

def _almost_equal(a: Array, b: Array, tol: float = 1e-9) -> bool:
    if a.shape != b.shape:
        return False
    return np.allclose(a, b, atol=tol, rtol=0)

def debug_term_diff(old_g, new_o, max_show=30):
    old_terms = set(old_g.terms_dict.keys())
    new_terms = set(new_o.ids)
    extra = sorted(new_terms - old_terms)
    print(f"new-only terms: {len(extra)}")
    pos = new_o.id_to_index
    for go in extra[:max_show]:
        i = pos[go]
        n_par = int(new_o.dag[i].sum())          # parents in-namespace
        n_ch = int(new_o.dag[:, i].sum())        # children in-namespace
        print(f"{go} parents={n_par} children={n_ch}")

def compare_old_new(
    old: OldGraph,
    new: _OntologyNS,
    check_ia: bool = True,
    verbose: bool = True,
) -> None:
    """Raise AssertionError if anything diverges. Prints a short diff when verbose."""
    # 1) term set equality
    old_terms = set(old.terms_dict.keys())
    new_terms = set(new.ids)
    debug_term_diff(old, new)
    valid_terms = set(old.terms_dict.keys())
    filtered_new_ids = [go for go in new.ids if go in valid_terms]
    assert old_terms == new_terms, f"Term set differs: old-only={len(old_terms-new_terms)} new-only={len(new_terms-old_terms)}"

    # 2) edges (child->parent) equality over full set
    edges_old = _edges_from_old(old)
    edges_new = _edges_from_new(new)
    assert edges_old == edges_new, (
        f"Edge set differs: old-only={len(edges_old-edges_new)} new-only={len(edges_new-edges_old)}"
    )

    # 3) adjacency equality after aligning to SAME order (use sorted GO IDs for determinism)
    common_order = sorted(new_terms)
    A_old = _aligned_adjacency(common_order, edges_old)
    A_new = _aligned_adjacency(common_order, edges_new)
    assert (A_old == A_new).all(), "Adjacency matrices differ after alignment."

    # 4) orphans / TOI rule
    toi_old = np.nonzero(old.dag.sum(axis=1) > 0)[0] if not np.all(old.toi == np.arange(old.dag.shape[0])) else np.arange(old.dag.shape[0])
    keep_orphans_old = np.array_equal(old.toi, np.arange(old.dag.shape[0]))
    keep_orphans_new = np.array_equal(new.toi, np.arange(len(new.ids)))
    assert keep_orphans_old == keep_orphans_new, f"allow_orphans policy differs: old={keep_orphans_old} new={keep_orphans_new}"

    # 5) IA values (when provided)
    if check_ia and (old.ia is not None) and (new.ia is not None):
        # align IA by GO ID
        idx_old = {go: meta['index'] for go, meta in old.terms_dict.items()}
        idx_new = new.id_to_index
        ia_old_vec = np.array([old.ia[idx_old[g]] for g in common_order], dtype=float)
        ia_new_vec = np.array([new.ia[idx_new[g]] for g in common_order], dtype=float)
        assert _almost_equal(ia_old_vec, ia_new_vec, tol=1e-8), "IA vectors differ after alignment."

    if verbose:
        print(f"[OK] {new.namespace} — terms={len(new_terms)} edges={len(edges_new)} allow_orphans={keep_orphans_new}")

# -------------------------- convenience runner --------------------------

def run_equivalence(
    obo_file: str,
    ia_file: Optional[str] = None,
    valid_rel: Tuple[str, ...] = ("is_a", "part_of"),
    allow_orphans: bool = True,
) -> None:
    """
    Build old CAFA Graphs and new GOATOOLS adapters, then compare each aspect.
    """
    # --- OLD ---
    from cafaeval.parser import obo_parser as old_obo_parser  # or your previous local parser
    ia = None
    if ia_file:
        # old Graph expects ia as dict (GO -> float); reuse your old ia_parser if needed
        from cafaeval.parser import ia_parser as old_ia_parser
        ia = old_ia_parser(ia_file)

    per_ns_old = old_obo_parser(obo_file, valid_rel=valid_rel, ia_file=ia_file, orphans=allow_orphans)
    # map namespaces to aspects
    ns2aspect = {
        "molecular_function": "MFO",
        "biological_process": "BPO",
        "cellular_component": "CCO",
    }
    old_graphs: Dict[str, OldGraph] = {}
    for ns, g in per_ns_old.items():
        old_graphs[ns2aspect[ns]] = g

    # --- NEW ---
    new_ont = GOOntology(valid_rel=valid_rel, allow_orphans=allow_orphans).load(
        obo_file=obo_file, ia_file=ia_file
    )

    # --- COMPARE ---
    for aspect in ("MFO", "BPO", "CCO"):
        if aspect not in old_graphs or not new_ont.has_aspect(aspect):
            print(f"[SKIP] {aspect} missing in one of the builds")
            continue
        old_g = old_graphs[aspect]
        new_o = new_ont._ont[aspect]  # internal adapter
        compare_old_new(old_g, new_o, check_ia=True, verbose=True)


if __name__ == "__main__":
    # Example CLI run:
    # python tests/test_go_equivalence.py
    run_equivalence(
        obo_file="data/benchmarks/cafa5/Train/go-basic.obo",
        ia_file=None,  # or "IA.txt"
        valid_rel=("is_a", "part_of"),
        allow_orphans=True,
    )
