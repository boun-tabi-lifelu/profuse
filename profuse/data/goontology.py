# profuse/ontology/go_ontology.py

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple, Literal, Mapping
from pathlib import Path
import logging
import re
import numpy as np

from goatools.obo_parser import GODag

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

OntologyAspect = Literal["MFO", "BPO", "CCO"]

_NAMESPACE_TO_ASPECT: Dict[str, OntologyAspect] = {
    "molecular_function": "MFO",
    "biological_process": "BPO",
    "cellular_component": "CCO",
}
_ASPECT_TO_NAMESPACE = {v: k for k, v in _NAMESPACE_TO_ASPECT.items()}



def _ia_parser(ia_file: Path) -> Dict[str, float]:
    """
    Parse IA (information accretion / information content) file.
    Accepts whitespace/CSV/TSV, ignores comments/headers. Expects::
    
        GO:0008150 0.123
    """
    ia: Dict[str, float] = {}
    with open(ia_file, "r") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith(("#", "!", "//")):
                continue
            parts = re.split(r"[,\t ]+", line)
            if len(parts) < 2:
                continue
            term, val = parts[0], parts[1]
            if not term.startswith("GO:"):
                continue
            try:
                ia[term] = float(val)
            except ValueError:
                continue
    return ia



@dataclass
class _OntologyNS:
    """Adapter over GOATOOLS data for a single GO namespace (aspect)."""
    namespace: str                                  # e.g., 'biological_process'
    ids: List[str]                                  # index -> GO ID
    id_to_index: Dict[str, int]                     # GO ID -> index
    alt_to_ids: Dict[str, Set[str]]                 # alt_id -> {canonical ids}
    dag: np.ndarray                                 # [N, N] bool; dag[i,j]=True if child i has parent j
    parents: List[List[int]]                        # index -> list[parent indices]
    children: List[List[int]]                       # index -> list[child indices]
    order: np.ndarray                               # topological order (roots first)
    toi: np.ndarray                                 # “terms of interest”: all or only with parents
    ic: Dict[str, float] = field(default_factory=dict)                       # information content per term id
    ic_arr: Optional[np.ndarray] = None             # information content per term index
    toi_ia: Optional[np.ndarray] = None             # indices with IA>0

    @property
    def N(self) -> int:
        return len(self.ids)

    def set_ia(self, ia_map: Mapping[str, float]) -> None:
        ia = np.zeros(self.N, dtype=float)
        for go_id, idx in self.id_to_index.items():
            v = ia_map.get(go_id)
            if v is not None:
                ia[idx] = v
        self.ic = ia_map
        np.nan_to_num(ia, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        self.ic_arr = ia
        self.toi_ia = np.nonzero(self.ic_arr > 0)[0]

    def get_ic(self, term_id: str) -> float:
        return self.ic.get(term_id, 0.0)

def _build_ontologies_from_goatools(
    obo_file: Path | str,
    valid_rel: Tuple[str, ...] = ("is_a", "part_of"),
    ia_map: Optional[Mapping[str, float]] = None,
    include_orphans: bool = True,
) -> Dict[OntologyAspect, _OntologyNS]:
    """Parse OBO with GOATOOLS and construct per-aspect adapters."""
    godag = GODag(str(obo_file), optional_attrs={"relationship"})

    per_ns_ids: Dict[str, List[str]] = {
        "biological_process": [],
        "molecular_function": [],
        "cellular_component": [],
    }
    altmap: Dict[str, Set[str]] = {}
    parents_by_id: Dict[str, List[str]] = {}

    # Collect nodes and allowed parent edges (within namespace)
    for go_id, term in godag.items():
   
        if getattr(term, "is_obsolete", False):
            continue
        ns = getattr(term, "namespace", None)
        if ns not in per_ns_ids:
            continue
        
        primary = term.id              # canonical GO ID
        if go_id != primary:
            # This is an alt_id alias key; skip to avoid creating a duplicate node
            # print(f"skipping {go_id} because it is an alt_id alias key")
            continue


        per_ns_ids[ns].append(go_id)

        # alt IDs
        for aid in getattr(term, "alt_ids", []) or []:
            altmap.setdefault(aid, set()).add(go_id)

        # parent relations
        p: List[str] = []
        if "is_a" in valid_rel:
            p += [t.id for t in term.parents]  # GOATOOLS GOTerm.parents is a set
        if "part_of" in valid_rel:
            rels = getattr(term, "relationship", {}) or {}
            p += [t.id for t in rels.get("part_of", set())]

        # dedup preserve order
        seen = set()
        parents_by_id[go_id] = [x for x in p if not (x in seen or seen.add(x))]

    out: Dict[OntologyAspect, _OntologyNS] = {}
    for ns, go_ids in per_ns_ids.items():
        ids = list(go_ids)
        id_to_index = {g: i for i, g in enumerate(ids)}
        N = len(ids)
        dag = np.zeros((N, N), dtype=bool)
        parents_idx: List[List[int]] = [[] for _ in range(N)]
        children_idx: List[List[int]] = [[] for _ in range(N)]

            # keep only within-namespace edges
        for child in ids:
            i = id_to_index[child]
            for par in parents_by_id.get(child, []):
                j = id_to_index.get(par)
                if j is not None:
                    dag[i, j] = True
                    parents_idx[i].append(j)
                    children_idx[j].append(i)

        # indegree = number of incoming edges (children) into each column (parent)
        indeg = dag.sum(axis=0).astype(int)             # shape [N]; “how many children does node have”
        queue = [k for k in range(N) if indeg[k] == 0]  # start from leaves (no children)
        order: list[int] = []
        while queue:
            v = queue.pop(0)
            order.append(v)
            # move upward: for each parent of the leaf v, reduce its remaining children count
            for parent in parents_idx[v]:
                indeg[parent] -= 1
                if indeg[parent] == 0:
                    queue.append(parent)
        order = np.asarray(order, dtype=int)
        if len(order) != N:
            raise ValueError(f"{ns}: graph is not acyclic (len(order)={len(order)} != N={N})")

        if include_orphans:
            toi = np.arange(N, dtype=int)
        else:
            toi = np.nonzero(dag.sum(axis=1) > 0)[0]

        aspect = _NAMESPACE_TO_ASPECT[ns]
        adapter = _OntologyNS(
            namespace=ns,
            ids=ids,
            id_to_index=id_to_index,
            alt_to_ids=altmap,
            dag=dag,
            parents=parents_idx,
            children=children_idx,
            order=np.asarray(order, dtype=int),
            toi=toi,
        )
        if ia_map:
            adapter.set_ia(ia_map)
        out[aspect] = adapter

    return out



@dataclass
class GOOntology:
    """
    GO ontology loader/holder using GOATOOLS, compatible with Profuse needs.
    - No dependency on CAFA Graph.
    - Exposes per-aspect adapters with IDs, index maps, DAG, topo order, IA.
    - Provides set- and matrix-based propagation helpers.
    
    """
    valid_rel: Iterable[str] = field(default_factory=lambda: ("is_a", "part_of"))  
    allow_orphans: bool = True

    # filled by load()
    _ont: Dict[OntologyAspect, _OntologyNS] = field(init=False, default_factory=dict)

    # lightweight metadata/utilities
    _alt_to_primary: Dict[str, str] = field(init=False, default_factory=dict)
    _term_namespace: Dict[str, str] = field(init=False, default_factory=dict)

    def load(self, obo_file: Path | str, ia_file: Optional[Path | str] = None,
             ia_map: Optional[Mapping[str, float]] = None) -> GOOntology:
        """
        Parse OBO (+ optional IA) and build per-aspect structures.
        Either provide ia_map (GO->float) directly or ia_file to be parsed.
        """
        if ia_map is None and ia_file is not None:
            ia_map = _ia_parser(Path(ia_file))

        self._ont = _build_ontologies_from_goatools(
            obo_file=obo_file,
            valid_rel=tuple(self.valid_rel),
            ia_map=ia_map,
            include_orphans=self.allow_orphans,
        )

        # Build alt->primary (pick the first canonical ID deterministically)
        self._alt_to_primary.clear()
        self._term_namespace.clear()
        for aspect, o in self._ont.items():
            ns = o.namespace
            for go_id in o.ids:
                self._term_namespace[go_id] = ns
            for alt_id, canon_set in o.alt_to_ids.items():
                primary = sorted(canon_set)[0]
                self._alt_to_primary[alt_id] = primary

        logger.info(
            "Built GO (relations=%s) aspects=%s sizes=%s",
            tuple(self.valid_rel),
            list(self._ont.keys()),
            {a: o.N for a, o in self._ont.items()},
        )
        return self

    # -------------------- lookups --------------------

    def has_aspect(self, aspect: OntologyAspect) -> bool:
        return aspect in self._ont

    def terms(self, aspect: Optional[OntologyAspect] = None) -> List[str]:
        if aspect:
            return list(self._ont[aspect].ids)
        all_terms: Set[str] = set()
        for o in self._ont.values():
            all_terms.update(o.ids)
        return sorted(all_terms)

    def aspect_of(self, go_id: str) -> Optional[OntologyAspect]:
        go_id = self.primary_id(go_id)
        ns = self._term_namespace.get(go_id)
        return _NAMESPACE_TO_ASPECT.get(ns) if ns else None

    def primary_id(self, go_id: str) -> str:
        """Map alt_id to canonical; if already canonical, returns unchanged."""
        return self._alt_to_primary.get(go_id, go_id)

    def map_to_primary(self, ids: Iterable[str]) -> List[str]:
        return [self.primary_id(g) for g in ids]

    def to_label_space(self, aspect: OntologyAspect, order: Literal["topo", "sorted"] = "topo"
                       ) -> Tuple[List[str], Dict[str, int]]:
        """
        Return ordered term list and {go_id->index}, .
        - 'topo': topological order (roots first) — safest for propagation.
        - 'sorted': alphabetical GO ID order (stable for logging/serialization).
        """
        o = self._ont[aspect]
        if order == "topo":
            ids = [o.ids[i] for i in o.order]
        elif order == "sorted":
            ids = sorted(o.ids)
        else:
            raise ValueError("order must be 'topo' or 'sorted'")
        idx = {t: i for i, t in enumerate(ids)}
        return ids, idx

    # ----------------- propagation (true-path rule) -----------------

    def propagate_set(
        self,
        aspect: OntologyAspect,
        gos: Iterable[str],
        exclude_generic: bool = True,
        extra_exclude: Optional[Iterable[str]] = None,
    ) -> Set[str]:
        """
        Propagate a set of GO IDs to all ancestors within the aspect DAG (true-path rule),
        then drop generic umbrella terms like BP root, cellular process, and MF root.

        Args:
            aspect : {"MFO","BPO","CCO"}
            gos : Iterable[str]
                Input GO IDs (alt IDs are mapped to primary).
            exclude_generic : bool
                If True, exclude:
                
                - BPO: GO:0008150 (biological_process) 
                - MFO: GO:0003674 (molecular_function)
                - CCO: GO:0005575 (cellular component)
                
            extra_exclude : Optional[Iterable[str]]
                Additional GO IDs to exclude after propagation.

        Returns:
            Set[str]
                Propagated GO IDs with requested exclusions applied.
        """
        o = self._ont[aspect]

        # 1) Build start set using canonical IDs
        start_idx = [o.id_to_index[g] for g in self.map_to_primary(gos) if g in o.id_to_index]

        # 2) DFS/BFS upward to parents
        seen: Set[int] = set(start_idx)
        stack = list(start_idx)
        while stack:
            i = stack.pop()
            for p in o.parents[i]:
                if p not in seen:
                    seen.add(p)
                    stack.append(p)

        out = {o.ids[i] for i in seen}

        # 3) Exclusions (generic umbrellas)
        if exclude_generic:
            exclude_map = {
                "BPO": {"GO:0008150"},      # biological_process root
                "MFO": {"GO:0003674"},      # molecular_function root
                "CCO": {"GO:0005575"},      # cellular component root
            }
            out -= exclude_map.get(aspect, set())

        if extra_exclude:
            out -= set(self.map_to_primary(extra_exclude))

        return out


    def propagate_annotations(self, aspect: OntologyAspect,
                              annotations: Mapping[str, Iterable[str]]) -> Dict[str, Set[str]]:
        """Propagate term sets for each uid."""
        return {uid: self.propagate_set(aspect, gos) for uid, gos in annotations.items()}

    def propagate_matrix(
        self,
        aspect: Literal["MFO", "BPO", "CCO"],
        input_matrix: np.ndarray,
        idx_topo: Dict[str, int],
        mode: Literal["max", "fill"] = "max",
    ) -> np.ndarray:
        """
        In-place upward propagation (true-path rule) matching CAFA behavior.
        For each term, set its value as the max of itself and all its children.
        Skips initial terms in order until the deepest annotated term.
        OntologyNS.order is the topological order of the terms.
        idx_topo is the mapping of term_id to index in the input matrix.
        Note that these are different from the order and index in the ontology. 
        Keep that in mind when traversing ontology terms and update corresponding indices in the input matrix.
        input_matrix is the matrix of scores, shape [num_proteins, num_terms].
        mode is the propagation mode, "max" or "fill".
        If mode is "max", the score of the term is set to the max of itself and all its children.
        If mode is "fill", the score of the term is set to the max of itself and all its children.
        The matrix is updated in place.
        
        Args:
            aspect: OntologyAspect
            input_matrix: np.ndarray [num_proteins, num_terms]
            idx_topo: Dict[str, int]
            mode: Literal["max", "fill"]
        Returns:
            np.ndarray
        """
        mat = input_matrix.copy()
        o = self._ont[aspect]
        order = o.order
        # Find the first term in topological order that has any annotation
        deepest_idx_candidates = np.where(np.sum(mat[:, order], axis=0) > 0)[0]
        if deepest_idx_candidates.size == 0:
            raise ValueError("Matrix is empty")
        deepest = deepest_idx_candidates[0]

        # Remove leaves (terms before deepest in order)
        order_ = np.delete(order, np.arange(0, deepest))
        
        for i in order_:
            # children: rows in DAG where child -> parent(i)
            children = np.where(o.dag[:, i])[0]
            i_in_mat = idx_topo[o.ids[i]]
            # print(i, order[i], i_in_mat, o.ids[i], o.parents[i])
            if children.size > 0:
                # cols = children + self
                children_in_mat = [idx_topo[o.ids[c]] for c in children]
                cols = np.concatenate((children_in_mat, [i_in_mat]))
                if mode == "max":
                    
                    #print(o.ids[i], o.ids[children], mat[:, i_in_mat], mat[:, cols])
                    # proteins have any positive score in these columns
                    mat[:, i_in_mat] = mat[:, cols].max(axis=1)
                    #print(mat[:, i_in_mat])
                elif mode == "fill":
                    rows = np.where(mat[:, i_in_mat] == 0)[0]
                    #print(rows, mat[rows, i], mat[rows, cols], mat[rows, cols].max(axis=1))
                    if rows.size:
                        idx = np.ix_(rows, cols)
                        mat[rows, i_in_mat] = mat[idx].max(axis=1)
                else:
                    raise ValueError("mode must be 'max' or 'fill'")
        return mat

    def get_ontology(self, aspect: OntologyAspect) -> _OntologyNS:
        return self._ont[aspect]

    def id_to_index(self, aspect: OntologyAspect) -> Dict[str, int]:
        """Canonical GO ID -> index in the native (construction-time) order `o.ids`."""
        return dict(self._ont[aspect].id_to_index)

    def indices_in_topo_order(self, aspect: OntologyAspect) -> np.ndarray:
        """Indices that reorder from native order to topological order."""
        return np.asarray(self._ont[aspect].order, dtype=int)

    def adjacency(self, aspect: OntologyAspect) -> np.ndarray:
        """Return the boolean DAG adjacency [N, N] (child row -> parent col)."""
        return self._ont[aspect].dag

    def ia(self, aspect: OntologyAspect) -> Optional[np.ndarray]:
        """Return IA vector aligned to native order, if set."""
        return self._ont[aspect].ia


# --------------------------- example ---------------------------

if __name__ == "__main__":
    # Example usage
    ont = GOOntology(valid_rel=("is_a", "part_of"), allow_orphans=True).load(
        obo_file="data/benchmarks/cafa5/Train/go-basic.obo",
        ia_file=None,  # or supply a path
    )

    # label space in topological order (recommended for training/prop)
    ids_mf, idx_mf = ont.to_label_space("MFO", order="topo")
    print(ids_mf)
    # propagate a set
    propagated = ont.propagate_set("BPO", {"GO:0050896"})

    print(f"Propagated terms: {len(propagated)}")
    print(propagated)
    
    propagated = ont.propagate_set("BPO", {"GO:1904714"})

    print(f"Propagated terms: {len(propagated)}")
    print(propagated)
 

    # propagate a score vector aligned to topo order
    import numpy as np
    scores = np.zeros(len(ids_mf), dtype=float)
    if "GO:0003824" in idx_mf:  # catalytic activity
        scores[idx_mf["GO:0003824"]] = 0.7
    scores = ont.propagate_matrix("MFO", scores, order_mode="max")
    print(scores)
