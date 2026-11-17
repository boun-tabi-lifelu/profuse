# profuse/ontology/go_ontology.py

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple, Literal, Mapping, TYPE_CHECKING
from pathlib import Path
from functools import lru_cache
import logging
import re
import numpy as np

from goatools.obo_parser import GODag

if TYPE_CHECKING:
    from profuse.data.dataset import ProteinDataset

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
    _ancestor_cache: Dict[str, Set[str]] = field(default_factory=dict, init=False, repr=False)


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
    
    def get_parent_ids(self, term_id: str) -> List[str]:
        """Direct parent GO IDs (within-namespace) for term_id."""
        idx = self.id_to_index.get(term_id)
        if idx is None:
            return []
        return [self.ids[p] for p in self.parents[idx]]


    def get_ancestor_ids(self, term_id: str) -> Set[str]:
        cached = self._ancestor_cache.get(term_id)
        if cached is not None:
            return cached

        idx = self.id_to_index.get(term_id)
        if idx is None:
            self._ancestor_cache[term_id] = set()
            return self._ancestor_cache[term_id]

        visited: Set[int] = set()
        stack = list(self.parents[idx])
        while stack:
            p = stack.pop()
            if p in visited:
                continue
            visited.add(p)
            stack.extend(self.parents[p])

        out = {self.ids[i] for i in visited}
        self._ancestor_cache[term_id] = out
        return out

def _build_ontologies_from_goatools(
    obo_file: Path | str,
    valid_rel: Tuple[str, ...] = ("is_a", "part_of"),
    ia_map: Optional[Mapping[str, float]] = None,
    include_orphans: bool = True,
    optional_attrs: Optional[set[str]] = None,
    godag: Optional[GODag] = None,  # Keep for backward compatibility
) -> Dict[OntologyAspect, _OntologyNS]:
    """
    Parse OBO with GOATOOLS and construct per-aspect adapters.
    
    IMPORTANT: Obsolete terms are ALWAYS filtered out from the ontology DAG,
    regardless of the obsolete handling strategy used later. This is because:
    1. Obsolete terms have no valid namespace/aspect
    2. They cannot participate in propagation (no parent relationships)
    3. Strategy (remove/replace/keep) only affects dataset annotations, not the DAG
    
    Use handle_obsolete_terms() on ProteinDataset to manage obsolete annotations.
    
    Args:
        obo_file: Path to GO OBO file
        valid_rel: Tuple of valid relationship types
        ia_map: Optional information content mapping
        include_orphans: Whether to include orphan terms
        optional_attrs: Set of optional attributes to load from OBO file.
                       Defaults to {"relationship"} if None.
                       Ignored if godag is provided.
        godag: Pre-loaded GODag instance (optional, for backward compatibility).
               If provided, optional_attrs is ignored and this GODag is used directly.
    """
    # Backward compatibility: use pre-loaded godag if provided
    if godag is not None:
        # User provided a pre-loaded GODag - use it directly
        pass
    else:
        # Standard path: load GODag with optional_attrs
        if optional_attrs is None:
            optional_attrs = {"relationship"}
        
        godag = GODag(str(obo_file), optional_attrs=optional_attrs)

    per_ns_ids: Dict[str, List[str]] = {
        "biological_process": [],
        "molecular_function": [],
        "cellular_component": [],
    }
    altmap: Dict[str, Set[str]] = {}
    parents_by_id: Dict[str, List[str]] = {}

    # Collect nodes and allowed parent edges (within namespace)
    for go_id, term in godag.items():
        # KEEP THIS: Filter obsolete terms from ontology DAG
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
    GO ontology loader/holder using GOATOOLS, compatible with profuse needs.
    - No dependency on CAFA Graph.
    - Exposes per-aspect adapters with IDs, index maps, DAG, topo order, IA.
    - Provides set- and matrix-based propagation helpers.
    
    """
    valid_rel: Iterable[str] = field(default_factory=lambda: ("is_a", "part_of"))  
    allow_orphans: bool = True

    # filled by load()
    _ont: Dict[OntologyAspect, _OntologyNS] = field(init=False, default_factory=dict)
    _godag: Optional[GODag] = field(init=False, default=None)  # Store GODag for obsolete checking

    # lightweight metadata/utilities
    _alt_to_primary: Dict[str, str] = field(init=False, default_factory=dict)
    _term_namespace: Dict[str, str] = field(init=False, default_factory=dict)
    _obsolete_terms: Dict[str, Optional[str]] = field(init=False, default_factory=dict)  # obsolete -> replaced_by

    def load(self, obo_file: Path | str, ia_file: Optional[Path | str] = None,
             ia_map: Optional[Mapping[str, float]] = None,
             optional_attrs: Optional[set[str]] = None,
             load_obsolete: bool = False) -> "GOOntology":
        """
        Parse OBO (+ optional IA) and build per-aspect structures.
        Either provide ia_map (GO->float) directly or ia_file to be parsed.
        
        Args:
            obo_file: Path to GO OBO file
            ia_file: Optional path to IA file
            ia_map: Optional pre-computed IA mapping
            optional_attrs: Set of optional attributes to load from OBO file.
                           If None, uses default minimal set {"relationship"}.
                           To handle obsolete terms, include {"replaced_by", "consider"}.
            load_obsolete: If True, loads obsolete terms for tracking and handling.
                          Requires optional_attrs to include {"replaced_by", "consider"}.
                          Default: False (backward compatible - no obsolete handling).
        """
        if ia_map is None and ia_file is not None:
            ia_map = _ia_parser(Path(ia_file))

        # Backward compatible: default to minimal attributes
        if optional_attrs is None:
            optional_attrs = {"relationship"}
        else:
            optional_attrs = set(optional_attrs)  # Make a copy to avoid mutating input

        # Only load obsolete-related attributes if explicitly requested
        if load_obsolete:
            optional_attrs.update({"replaced_by", "consider"})
            self._godag = GODag(str(obo_file), optional_attrs=optional_attrs, load_obsolete=True)
            
            # Collect obsolete terms
            self._obsolete_terms.clear()
            for go_id, term in self._godag.items():
                if getattr(term, "is_obsolete", False):
                    replaced_by = getattr(term, "replaced_by", None)
                    if replaced_by:
                        replaced_by = list(replaced_by)[0] if isinstance(replaced_by, set) else replaced_by
                    self._obsolete_terms[go_id] = replaced_by
        else:
            # Backward compatible: load without obsolete tracking
            self._godag = None
            self._obsolete_terms.clear()

        # THIRD: Build ontologies (this will filter obsolete terms from DAG)
        self._ont = _build_ontologies_from_goatools(
            obo_file=obo_file,
            valid_rel=tuple(self.valid_rel),
            ia_map=ia_map,
            include_orphans=self.allow_orphans,
            optional_attrs=optional_attrs,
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
            "Built GO (relations=%s) aspects=%s sizes=%s%s",
            tuple(self.valid_rel),
            list(self._ont.keys()),
            {a: o.N for a, o in self._ont.items()},
            f", obsolete_terms={len(self._obsolete_terms)}" if load_obsolete else "",
        )
        return self

    def is_obsolete(self, go_id: str) -> bool:
        """Check if a GO term is obsolete."""
        return go_id in self._obsolete_terms

    def get_replacement(self, go_id: str) -> Optional[str]:
        """Get the replacement term for an obsolete term, if available."""
        return self._obsolete_terms.get(go_id)

    def handle_obsolete_term(self, go_id: str, strategy: Literal["remove", "replace", "keep"] = "remove") -> Optional[str]:
        """
        Handle obsolete GO terms based on strategy.
        
        Args:
            go_id: GO term ID to check
            strategy: How to handle obsolete terms:
                - "remove": Return None (term will be filtered out)
                - "replace": Return replaced_by term if available, else return original term (will have aspect=None)
                - "keep": Return original term unchanged
        
        Returns:
            GO term ID to use, or None if term should be removed
        """
        if not self.is_obsolete(go_id):
            return go_id
        
        if strategy == "remove":
            return None
        elif strategy == "replace":
            replacement = self.get_replacement(go_id)
            if replacement:
                # Recursively handle replacement in case it's also obsolete
                return self.handle_obsolete_term(replacement, strategy="replace")
            else:
                # No replacement available, keep the term
                return go_id
        elif strategy == "keep":
            return go_id
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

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
    ) -> Set[str]:
        """
        Propagate a set of GO IDs to all ancestors within the aspect DAG (true-path rule).
        Root terms (GO:0003674, GO:0008150, GO:0005575) are included in the output;
        callers that need them excluded must filter afterward.

        Args:
            aspect : {"MFO","BPO","CCO"}
            gos : Iterable[str]
                Input GO IDs (alt IDs are mapped to primary).

        Returns:
            Set[str]
                Propagated GO IDs including root terms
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


@dataclass
class IACalculator:
    """
    Information Accretion (IA) / Information Content calculator for GO terms.
    
    Computes IA values based on term frequency in annotation data following the CAFA methodology.
    IA is defined as: IA(term) = -log2(proteins_with_term / proteins_with_all_parents)
    
    Higher IA values indicate more specific/informative terms.
    
    References:
        - CAFA Methodology: https://www.kaggle.com/competitions/cafa-5-protein-function-prediction/discussion/405237
        - Original Implementation: https://github.com/BioComputingUP/CAFA-evaluator
    
    Note: This implementation follows the CAFA methodology but uses a different computational approach
    (sparse matrices for efficiency). Results should be comparable to the original implementation.
    """
    
    ontology: GOOntology
    
    def compute_ia(
        self,
        dataset: 'ProteinDataset',
        propagate: bool = False,
    ) -> Dict[str, float]:
        """
        Compute Information Accretion for all GO terms based on annotation frequency.
        
        Args:
            dataset: ProteinDataset containing protein records with GO annotations.
            propagate: If True, propagate terms to ancestors before computing IA.
                      Should match whether your annotations are already propagated.
        
        Returns:
            Dict mapping GO term ID -> IA value (float)
            
        Example:
            >>> from profuse.data.dataset import ProteinDataset
            >>> from profuse.data.dataset_manager import ProteinDatasetManager
            >>> 
            >>> # Load dataset using manager
            >>> mgr = ProteinDatasetManager(dataset_name="cafa5")
            >>> train_records = mgr.get_split_records("train")
            >>> train_dataset = ProteinDataset(records={r.uid: r for r in train_records})
            >>> 
            >>> # Compute IA
            >>> calculator = IACalculator(ontology=ont)
            >>> ia_map = calculator.compute_ia(train_dataset, propagate=True)
        """
        from scipy.sparse import dok_matrix
        from collections import Counter
        
        # Compute IA per aspect
        logger.info("Computing Information Accretion from ProteinDataset")
        ia_results = {}
        
        for aspect in ["MFO", "BPO", "CCO"]:
            if not self.ontology.has_aspect(aspect):
                continue
            
            # Extract annotations for this aspect
            protein_terms = {}  # protein_id -> List[term_id]
            for protein_id, record in dataset.records.items():
                terms = [ann.term_id for ann in record.go_annotations if ann.aspect == aspect]
                if terms:
                    protein_terms[protein_id] = terms
            
            if not protein_terms:
                continue
            
            # Propagate if requested
            if propagate:
                logger.info(f"Propagating {aspect} terms to ancestors")
                protein_terms = self._propagate_protein_terms(aspect, protein_terms)
            
            # Compute IA for this aspect
            aspect_ia = self._compute_aspect_ia_from_dict(aspect, protein_terms)
            ia_results.update(aspect_ia)
        
        return ia_results
    
    def _propagate_protein_terms(
        self,
        aspect: OntologyAspect,
        protein_terms: Dict[str, List[str]]
    ) -> Dict[str, List[str]]:
        """
        Propagate GO terms for each protein to include all ancestors.
        
        Args:
            aspect: Ontology aspect
            protein_terms: Dict mapping protein_id -> List[term_id]
        
        Returns:
            Dict mapping protein_id -> List[term_id] (with ancestors included)
        """
        propagated = {}
        for protein_id, terms in protein_terms.items():
            all_terms = set()
            for term in terms:
                all_terms.add(term)
                all_terms.update(self.ontology.propagate_set(aspect, {term}))
            propagated[protein_id] = list(all_terms)
        return propagated
    
    def _compute_aspect_ia_from_dict(
        self,
        aspect: OntologyAspect,
        protein_terms: Dict[str, List[str]]
    ) -> Dict[str, float]:
        """
        Compute IA for all terms in a single aspect from protein-term dictionary.
        
        Args:
            aspect: Ontology aspect
            protein_terms: Dict mapping protein_id -> List[term_id]
        
        Returns:
            Dict mapping GO term ID -> IA value
        """
        from scipy.sparse import dok_matrix
        from collections import Counter
        
        ont_ns = self.ontology.get_ontology(aspect)
        
        # Get all terms in topological order
        all_terms = ont_ns.ids
        term_to_idx = {t: i for i, t in enumerate(all_terms)}
        
        # Build term count matrix: [num_proteins x num_terms]
        unique_proteins = list(protein_terms.keys())
        protein_to_idx = {p: i for i, p in enumerate(unique_proteins)}
        
        num_proteins = len(unique_proteins)
        num_terms = len(all_terms)
        
        # Use sparse matrix for efficiency
        count_matrix = dok_matrix((num_proteins + 1, num_terms), dtype=np.int32)
        count_matrix[-1, :] = 1  # Dummy protein to avoid division by zero
        
        # Fill count matrix
        for protein_id, terms in protein_terms.items():
            protein_idx = protein_to_idx[protein_id]
            term_counts = Counter(terms)
            
            for term, count in term_counts.items():
                if term in term_to_idx:
                    term_idx = term_to_idx[term]
                    count_matrix[protein_idx, term_idx] = count
        
        # Convert to CSC for efficient column access
        count_matrix = count_matrix.tocsc()
        
        # Compute IA for each term
        ia_map = {}
        for term in all_terms:
            term_idx = term_to_idx[term]
            ia_value = self._calc_term_ia(term, term_idx, count_matrix, ont_ns, term_to_idx)
            ia_map[term] = ia_value
        
        return ia_map
    
    def _calc_term_ia(
        self,
        term: str,
        term_idx: int,
        count_matrix,
        ont_ns: _OntologyNS,
        term_to_idx: Dict[str, int]
    ) -> float:
        """
        Calculate IA for a single term.
        
        IA(term) = -log2(proteins_with_term / proteins_with_all_parents)
        
        If the term has no parents or all proteins with parents also have the term,
        IA is 0 (least informative).
        """
        # Get immediate parents (direct ancestors)
        parent_indices = ont_ns.parents[ont_ns.id_to_index[term]]
        
        if len(parent_indices) == 0:
            # Root term has IA = 0
            return 0.0
        
        # Count proteins annotated with this term
        prots_with_term = count_matrix[:, term_idx].sum()
        
        # Count proteins annotated with ALL parents
        parent_term_indices = [term_to_idx[ont_ns.ids[p]] for p in parent_indices if ont_ns.ids[p] in term_to_idx]
        
        if len(parent_term_indices) == 0:
            return 0.0
        
        # Proteins must have all parents
        num_parents = len(parent_term_indices)
        parent_counts = count_matrix[:, parent_term_indices].sum(axis=1)
        prots_with_all_parents = (parent_counts == num_parents).sum()
        
        # Avoid division by zero or invalid log
        if prots_with_all_parents == 0 or prots_with_term == 0:
            return 0.0
        
        if prots_with_term >= prots_with_all_parents:
            # Term is as common as having all parents (no additional information)
            return 0.0
        
        # Compute IA
        ia = -np.log2(prots_with_term / prots_with_all_parents)
        
        return float(ia)
    
    def save_ia_file(self, ia_map: Dict[str, float], output_path: Path | str) -> None:
        """
        Save computed IA values to a file in the standard format.
        
        Format: tab-separated, one term per line: GO:XXXXXXX<tab>IA_value
        
        Args:
            ia_map: Dictionary mapping GO term ID -> IA value
            output_path: Path to save the IA file
        """
        import pandas as pd
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Create DataFrame and sort by term ID for consistency
        ia_df = pd.DataFrame([
            {'term': term, 'ia': ia_value}
            for term, ia_value in sorted(ia_map.items())
        ])
        
        # Save without header
        ia_df.to_csv(output_path, sep='\t', index=False, header=False)
        logger.info(f"Saved IA values for {len(ia_map)} terms to {output_path}")
    
    def compute_ia_from_file(
        self,
        annotations_path: Path | str,
        propagate: bool = False,
    ) -> Dict[str, float]:
        """
        Compute IA from an annotation file (legacy convenience method).
        
        Args:
            annotations_path: Path to TSV file with columns 'EntryID' and 'term'.
                            Can be with or without header row.
            propagate: Whether to propagate terms before computing IA
        
        Returns:
            Dictionary mapping GO term ID -> IA value
            
        Note:
            This is a convenience method that converts file data to ProteinDataset internally.
            For better integration with the codebase, prefer using compute_ia() with ProteinDataset directly.
        """
        import pandas as pd
        from profuse.data.dataset import ProteinDataset, ProteinRecord, GOAnnotation
        
        logger.info(f"Loading annotations from {annotations_path}")
        
        # Try loading with header first
        annotations_df = pd.read_csv(annotations_path, sep='\t')
        
        # Check if it has the required columns
        if 'EntryID' not in annotations_df.columns or 'term' not in annotations_df.columns:
            # Try without header (common in benchmark files)
            annotations_df = pd.read_csv(annotations_path, sep='\t', header=None)
            
            # Assign column names based on number of columns
            if len(annotations_df.columns) >= 2:
                annotations_df.columns = ['EntryID', 'term'] + [f'col_{i}' for i in range(2, len(annotations_df.columns))]
            else:
                raise ValueError(f"Annotation file must have at least 2 columns, found {len(annotations_df.columns)}")
        
        # Add aspect column if missing
        if 'aspect' not in annotations_df.columns:
            annotations_df['aspect'] = annotations_df['term'].apply(
                lambda term: self.ontology.aspect_of(self.ontology.primary_id(term))
            )
        
        # Convert to ProteinDataset
        records = {}
        for protein_id, group_df in annotations_df.groupby('EntryID'):
            go_annotations = [
                GOAnnotation(term_id=row['term'], aspect=row['aspect'])
                for _, row in group_df.iterrows()
                if row['aspect'] in ['MFO', 'BPO', 'CCO']
            ]
            records[protein_id] = ProteinRecord(
                uid=protein_id,
                go_annotations=go_annotations
            )
        
        dataset = ProteinDataset(records=records)
        return self.compute_ia(dataset, propagate=propagate)
    
    @classmethod
    def from_annotations(
        cls,
        ontology: GOOntology,
        annotations_path: Path | str,
        output_path: Optional[Path | str] = None,
        propagate: bool = False,
    ) -> Dict[str, float]:
        """
        Convenience method to compute IA from an annotation file and optionally save it.
        
        Args:
            ontology: Loaded GOOntology instance
            annotations_path: Path to TSV file with columns 'EntryID' and 'term'
            output_path: If provided, save IA values to this file
            propagate: Whether to propagate terms before computing IA
        
        Returns:
            Dictionary mapping GO term ID -> IA value
        
        Example:
            >>> ont = GOOntology().load("go-basic.obo")
            >>> ia_map = IACalculator.from_annotations(
            ...     ontology=ont,
            ...     annotations_path="train_annotations.tsv",
            ...     output_path="IA.txt",
            ...     propagate=True
            ... )
        """
        # Create calculator and compute IA
        calculator = cls(ontology=ontology)
        ia_map = calculator.compute_ia_from_file(annotations_path, propagate=propagate)
        
        # Save if requested
        if output_path:
            calculator.save_ia_file(ia_map, output_path)
        
        return ia_map
    
    @classmethod
    def from_benchmark(
        cls,
        benchmark_path: Path | str,
        dataset_name: Optional[str] = None,
        obo_file: str = "go-basic.obo",
        output_file: str = "IA.txt",
        propagate: bool = True,
        force_recompute: bool = False,
    ) -> Dict[str, float]:
        """
        Compute or load IA for a benchmark dataset using registered dataset loaders.
        
        Checks if IA file exists, loads if found, otherwise computes from training data.
        Uses the dataset loader registry to load the full dataset (all aspects) before
        filtering to training split.
        
        Args:
            benchmark_path: Path to benchmark directory (e.g., data/benchmarks/cafa5)
            dataset_name: Name of the dataset to load via loader registry.
                        If None, attempts to infer from benchmark_path directory name.
            obo_file: Name of GO OBO file (default: go-basic.obo)
            output_file: Name of IA output file (default: IA.txt)
            propagate: Whether to propagate terms before computing IA
            force_recompute: If True, ignore existing IA file and recompute
        
        Returns:
            Dictionary mapping GO term ID -> IA value
        
        Example:
            >>> # Using dataset name (recommended)
            >>> ia_map = IACalculator.from_benchmark(
            ...     benchmark_path="data/benchmarks/cafa5",
            ...     dataset_name="cafa5",
            ...     propagate=True
            ... )
            >>> 
            >>> # Auto-infer dataset name from path
            >>> ia_map = IACalculator.from_benchmark(
            ...     benchmark_path="data/benchmarks/cafa5",
            ...     propagate=True
            ... )
        """
        from profuse.data.dataset import ProteinDataset
        
        benchmark_path = Path(benchmark_path)
        ia_path = benchmark_path / output_file
        
        # Load from cache if exists and not forcing recompute
        if ia_path.exists() and not force_recompute:
            logger.info(f"Loading existing IA file from {ia_path}")
            return _ia_parser(ia_path)
        
        # Infer dataset name from path if not provided
        if dataset_name is None:
            dataset_name = benchmark_path.name
            logger.info(f"Inferring dataset name from path: {dataset_name}")
        
        # Find OBO file
        obo_path = benchmark_path / obo_file
        if not obo_path.exists():
            raise FileNotFoundError(f"GO OBO file not found: {obo_path}")
        
        logger.info(f"Computing IA for benchmark at {benchmark_path}")
        
        # Load ontology
        ont = GOOntology(valid_rel=("is_a", "part_of"), allow_orphans=True)
        ont.load(obo_file=obo_path)
        
        # Load training data using ProteinDatasetManager
        # Important: We need ALL aspects for IA computation, so we load the raw dataset
        # and then access the underlying dataset directly before aspect filtering
        logger.info(f"Loading training data via ProteinDatasetManager (dataset={dataset_name})")
        
        # Load dataset without aspect filtering by accessing the loader directly
        from profuse.data.io.loader_registry import get_loader
        loader_fn = get_loader(dataset_name)
        if loader_fn is None:
            raise ValueError(f"No loader found for dataset: {dataset_name}")
        
        logger.info(f"Using custom loader_fn for dataset '{dataset_name}'")
        full_dataset = loader_fn(str(benchmark_path))
        
        # Get training split records
        train_records = [r for r in full_dataset.records.values() if r.metadata.get("split") == "train"]
        train_dataset = ProteinDataset(records={r.uid: r for r in train_records})
        
        logger.info(f"Loaded {len(train_dataset.records)} training proteins")
        
        # Compute IA
        calculator = cls(ontology=ont)
        ia_map = calculator.compute_ia(train_dataset, propagate=propagate)
        
        # Save IA file
        calculator.save_ia_file(ia_map, ia_path)
        
        return ia_map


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
