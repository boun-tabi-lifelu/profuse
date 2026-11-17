"""Homology-based label diffusion baseline (SPROF-GO / S2F).

Port of SPROF-GO's ``script/label_diffusion.py`` (Yuan et al., Brief.
Bioinform. 2023, https://github.com/biomed-AI/SPROF-GO, MIT licence), which
implements the S2F diffusion (Torres et al., Bioinformatics 2021):

1. Search the queries against the annotated reference set; reference hits
   above ``identity_cutoff`` become seeds.
2. Build a homology graph over seeds + queries from an all-vs-all search
   (edge weight = max similarity per pair, self = 1).
3. Re-weight edges with the Jaccard similarity of neighbourhoods, normalise
   by degree and form the graph Laplacian ``L``.
4. Diffuse: ``F = (I + lambda * L)^-1 [Y_seeds; P_queries]`` and return the
   query rows. ``P_queries`` are prior scores (e.g. a model's predictions);
   without a prior they are zero and only seed labels are propagated.

Both searches run with one alignment baseline (BLAST, DIAMOND, MMseqs2 or
Foldseek) and its settings; SPROF-GO uses DIAMOND --very-sensitive with 25
targets and e-value 1e-3. The similarity is the alignment's sequence identity,
or Foldseek's alntmscore when that aligner's ``similarity_metric='tm_score'``.

Differences from the reference code: the graph diagonal is set to 1
explicitly (the original relies on DIAMOND self-hits), graph nodes get
internal ids, and the query rows of ``(I + lambda * L)^-1`` come from sparse
LU solves instead of a full sparse inverse. The diffusion is transductive
over each prediction batch (``evaluate_dataset`` batches 5000 queries, the
same cap SPROF-GO's predict.py uses).
"""

import json
import logging
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as ssp
from scipy.sparse.linalg import splu

from profuse.label_space import load_prediction_label_map, normalize_label2id
from profuse.models.baselines.alignment_based import AlignmentBasedBaseline
from profuse.models.baselines.blast import BlastBaseline
from profuse.models.baselines.diamond import DiamondBaseline
from profuse.models.baselines.foldseek import FoldseekBaseline
from profuse.models.baselines.mmseqs2 import MMSeqs2Baseline

logger = logging.getLogger(__name__)

# Aligners label diffusion can run on, by the name used in configs.
ALIGNERS: Dict[str, type] = {
    "blast": BlastBaseline,
    "diamond": DiamondBaseline,
    "mmseqs2": MMSeqs2Baseline,
    "foldseek": FoldseekBaseline,
}
_DIFFUSION_KEYS = ("lamda", "identity_cutoff", "prior_predictions", "prior_label_map", "min_score", "tmp_dir")


# ---------------------------------------------------------------------- #
# Diffusion algorithm
# ---------------------------------------------------------------------- #

def homology_graph(
    num_nodes: int,
    hits: Sequence[Tuple[int, int, float]],
    identity_cutoff: float = 0.1,
) -> ssp.csr_matrix:
    """Symmetric identity graph: max identity per pair, diagonal 1, weights < cutoff dropped."""
    best: Dict[Tuple[int, int], float] = {}
    for i, j, ident in hits:
        if i == j:
            continue
        key = (i, j) if i < j else (j, i)
        if ident > best.get(key, 0.0):
            best[key] = ident
    rows, cols, data = list(range(num_nodes)), list(range(num_nodes)), [1.0] * num_nodes
    for (i, j), ident in best.items():
        if ident < identity_cutoff:
            continue
        rows += [i, j]
        cols += [j, i]
        data += [ident, ident]
    return ssp.csr_matrix((data, (rows, cols)), shape=(num_nodes, num_nodes))


def diffusion_laplacian(Q: ssp.csr_matrix) -> ssp.csr_matrix:
    """S2F Laplacian of the Jaccard-reweighted, degree-normalised homology graph."""
    Q = ssp.csr_matrix(Q, dtype=np.float64)
    co = (Q @ Q.T).tocoo()
    clen = np.asarray(Q.sum(axis=1)).ravel()
    jaccard = ssp.csr_matrix(
        (co.data / (clen[co.row] + clen[co.col] - co.data + 1.0), (co.row, co.col)),
        shape=Q.shape,
    )
    jq = jaccard.multiply(Q).tocoo()
    inv_degree = 1.0 / np.asarray(jq.sum(axis=1)).ravel()
    q_star = ssp.csr_matrix(
        (0.5 * jq.data * (inv_degree[jq.row] + inv_degree[jq.col]), (jq.row, jq.col)),
        shape=Q.shape,
    )
    degree = np.asarray(q_star.sum(axis=1)).ravel()
    return (ssp.diags(degree) - q_star).tocsr()


def diffuse(
    initial_scores: np.ndarray,
    seed_labels: ssp.spmatrix,
    Q: ssp.csr_matrix,
    *,
    lamda: float = 1.0,
    chunk_size: int = 256,
) -> np.ndarray:
    """Query rows of ``(I + lamda * L)^-1 [seed_labels; initial_scores]``.

    Graph nodes are ordered seeds first, then queries.
    """
    n_seed = seed_labels.shape[0]
    n_query = initial_scores.shape[0]
    n = n_seed + n_query
    if Q.shape != (n, n):
        raise ValueError(f"Graph shape {Q.shape} does not match {n_seed} seeds + {n_query} queries.")

    A = (ssp.identity(n, format="csc") + lamda * diffusion_laplacian(Q)).tocsc()
    lu = splu(A)
    seed_labels_t = ssp.csr_matrix(seed_labels, dtype=np.float64).T.tocsr()  # (C, n_seed)
    initial = np.asarray(initial_scores, dtype=np.float64)

    out = np.empty_like(initial)
    for start in range(0, n_query, chunk_size):
        stop = min(start + chunk_size, n_query)
        rhs = np.zeros((n, stop - start))
        rhs[n_seed + np.arange(start, stop), np.arange(stop - start)] = 1.0
        # A is symmetric, so A^-1 e_q is the q-th row of the diffusion kernel.
        kernel_t = lu.solve(rhs)                              # (n, k)
        from_seeds = (seed_labels_t @ kernel_t[:n_seed]).T    # (k, C)
        from_queries = kernel_t[n_seed:].T @ initial          # (k, C)
        out[start:stop] = from_seeds + from_queries
    return out


# ---------------------------------------------------------------------- #
# Baseline
# ---------------------------------------------------------------------- #

class LabelDiffusionBaseline(AlignmentBasedBaseline):
    """Homology label diffusion on any alignment baseline, optionally on top of prior predictions.

    ``aligner`` (a BLAST, DIAMOND, MMseqs2 or Foldseek baseline) holds the
    reference database and runs both the seed search and the all-vs-all graph
    search with its own settings (k, e-value, coverage, sensitivity); the
    database and train records live in the aligner's ``work_dir``.

    ``prior_predictions`` is a predictions CSV (protein_id, go_term_id, score),
    e.g. a neural model's test predictions; diffusion then runs in that
    model's label space (its ``*.go_terms_to_ids.json`` sidecar, or
    ``prior_label_map``), as in SPROF-GO. Without a prior the label space is
    the seeds' GO terms.

    ``tmp_dir`` holds the temporary all-vs-all database of each batch (default:
    the system temp directory), so the reference ``work_dir`` may be read-only
    or shared.
    """

    def __init__(
        self,
        aligner: AlignmentBasedBaseline,
        lamda: float = 1.0,
        identity_cutoff: float = 0.1,
        prior_predictions: Optional[str] = None,
        prior_label_map: Optional[str] = None,
        min_score: float = 0.0,
        tmp_dir: Optional[str] = None,
    ):
        if not isinstance(aligner, tuple(ALIGNERS.values())):
            raise TypeError(
                f"aligner must be one of {sorted(ALIGNERS)} baselines, got {type(aligner).__name__}."
            )
        super().__init__(
            scoring_scheme=aligner.scoring_scheme_name,
            k=aligner.k,
            coverage_threshold=aligner.coverage_threshold,
            evalue_threshold=aligner.evalue_threshold,
            max_predictions=aligner.max_predictions,
            work_dir=aligner.work_dir,
            db_basename=aligner.db_basename,
        )
        self.aligner = aligner
        self.lamda = float(lamda)
        self.identity_cutoff = float(identity_cutoff)
        self.prior_predictions = prior_predictions
        self.prior_label_map = prior_label_map
        self.min_score = float(min_score)
        self.tmp_dir = tmp_dir
        self._prior: Optional[Tuple[Dict[str, int], Dict[str, Dict[int, float]]]] = None

    @property
    def aligner_name(self) -> str:
        return next(name for name, cls in ALIGNERS.items() if isinstance(self.aligner, cls))

    @property
    def needs_query_sequences(self) -> bool:
        """False for Foldseek, which reads query structures from its ``query_input_dir`` by id."""
        return not isinstance(self.aligner, FoldseekBaseline)

    # ------------------------------------------------------------------ #
    # Database, artifacts and config: delegated to the aligner
    # ------------------------------------------------------------------ #

    def _build_database(self, train_data) -> None:
        self.aligner._build_database(train_data)

    def _run_alignment_search(self, query_seq: str, query_id: str) -> List[Dict[str, Any]]:
        return self.aligner._run_alignment_search(query_seq, query_id)

    def restore_artifact(self, root: str) -> None:
        super().restore_artifact(root)
        self.aligner.restore_artifact(root)

    def to_config_dict(self) -> Dict[str, Any]:
        return dict(
            aligner=self.aligner_name,
            aligner_config=self.aligner.to_config_dict(),
            lamda=self.lamda,
            identity_cutoff=self.identity_cutoff,
            prior_predictions=self.prior_predictions,
            prior_label_map=self.prior_label_map,
            min_score=self.min_score,
        )

    @classmethod
    def from_config_dict(cls, cfg: Dict[str, Any]) -> "LabelDiffusionBaseline":
        cfg = dict(cfg)
        name = cfg.pop("aligner", "diamond")
        aligner_cfg = cfg.pop("aligner_config", None)
        if aligner_cfg is None:
            # Flat config saved when label diffusion always ran on DIAMOND.
            aligner_cfg = {k: v for k, v in cfg.items() if k not in _DIFFUSION_KEYS}
            cfg = {k: v for k, v in cfg.items() if k in _DIFFUSION_KEYS}
        aligner = ALIGNERS[name].from_config_dict(dict(aligner_cfg))
        return cls(aligner=aligner, **cfg)

    # ------------------------------------------------------------------ #
    # Prediction
    # ------------------------------------------------------------------ #

    def _load_prior(self) -> Tuple[Dict[str, int], Dict[str, Dict[int, float]]]:
        """(label2id, {protein_id: {label_idx: score}}) from the prior predictions CSV."""
        if self._prior is None:
            path = Path(self.prior_predictions)
            df = pd.read_csv(path)
            if self.prior_label_map:
                with open(self.prior_label_map) as f:
                    label2id = normalize_label2id(json.load(f))
            else:
                label2id = load_prediction_label_map(path) or {
                    t: i for i, t in enumerate(sorted(df["go_term_id"].unique()))
                }
            df = df[df["go_term_id"].isin(label2id)]
            scores: Dict[str, Dict[int, float]] = {}
            for pid, term, score in zip(df["protein_id"].astype(str), df["go_term_id"], df["score"]):
                scores.setdefault(pid, {})[label2id[term]] = float(score)
            logger.info("Loaded prior predictions for %d proteins over %d terms from %s", len(scores), len(label2id), path)
            self._prior = (label2id, scores)
        return self._prior

    def predict(self, protein_id: str, record) -> List[str]:
        return [term for term, _ in self.predict_with_scores(protein_id, record)]

    def predict_with_scores(self, protein_id: str, record) -> List[Tuple[str, float]]:
        """Single-protein path (e.g. ensemble members): diffusion over a one-query graph."""
        return [(term, score) for _, term, score in self.predict_batch_with_scores([(protein_id, record)])]

    def predict_batch_with_scores(
        self, items: List[Tuple[str, Any]], num_threads: int = 0
    ) -> List[Tuple[str, str, float]]:
        if not items:
            return []
        self.ensure_train_records_loaded()
        seeds = self._seeds(items, num_threads=num_threads)

        # label space and prior scores
        if self.prior_predictions:
            label2id, prior = self._load_prior()
        else:
            terms = sorted({t for s in seeds for t in self.train_records[s].get_go_terms()})
            label2id, prior = {t: i for i, t in enumerate(terms)}, {}
        initial = np.zeros((len(items), len(label2id)))
        for q, (_, rec) in enumerate(items):
            for j, score in prior.get(str(rec.uid), {}).items():
                initial[q, j] = score
        if self.prior_predictions:
            logger.info("Label diffusion: %d of %d queries have prior scores.",
                        sum(str(rec.uid) in prior for _, rec in items), len(items))

        scores = self._diffuse_with_seeds(items, seeds, label2id, initial, num_threads=num_threads)
        id2label = {i: t for t, i in label2id.items()}
        q_rows, l_cols = np.nonzero(scores > self.min_score)
        results = [(items[q][1].uid, id2label[j], float(scores[q, j])) for q, j in zip(q_rows, l_cols)]
        logger.info("Generated %d predictions from batch", len(results))
        return results

    def diffuse_scores(
        self,
        items: List[Tuple[str, Any]],
        initial: np.ndarray,
        label2id: Dict[str, int],
        num_threads: int = 0,
    ) -> np.ndarray:
        """Diffuse given prior scores over the homology graph of ``items`` and the reference.

        ``initial`` is ``[len(items), len(label2id)]`` (row ``q`` is the prior of ``items[q]``);
        seed labels outside ``label2id`` are dropped, as with a prior file. Returns the
        diffused scores in the same shape. Used by the SPROF-GO ensemble combiner.
        """
        initial = np.asarray(initial, dtype=np.float64)
        if initial.shape != (len(items), len(label2id)):
            raise ValueError(f"initial has shape {initial.shape}; expected ({len(items)}, {len(label2id)}).")
        if not items:
            return initial
        self.ensure_train_records_loaded()
        seeds = self._seeds(items, num_threads=num_threads)
        return self._diffuse_with_seeds(items, seeds, label2id, initial, num_threads=num_threads)

    def _seeds(self, items: List[Tuple[str, Any]], num_threads: int = 0) -> List[str]:
        """Reference proteins hit by any query above the identity cutoff."""
        hits_by_query = self.aligner.search_batch(items, num_threads=num_threads)
        return sorted({
            hit["sseqid"]
            for hits in hits_by_query.values()
            for hit in hits
            if hit["sseqid"] in self.train_records
            and self.aligner.hit_similarity(hit) > self.identity_cutoff
        })

    def _diffuse_with_seeds(
        self,
        items: List[Tuple[str, Any]],
        seeds: List[str],
        label2id: Dict[str, int],
        initial: np.ndarray,
        num_threads: int = 0,
    ) -> np.ndarray:
        """Seed labels, homology graph over seeds + queries (seeds first), diffusion."""
        # Binary seed labels: a term listed twice for a seed (e.g. with two evidence codes)
        # counts once; the sparse constructor would sum duplicates to 2.
        pairs = sorted({
            (i, label2id[t])
            for i, s in enumerate(seeds)
            for t in self.train_records[s].get_go_terms()
            if t in label2id
        })
        rows = [i for i, _ in pairs]
        cols = [j for _, j in pairs]
        seed_labels = ssp.csr_matrix(
            (np.ones(len(rows)), (rows, cols)), shape=(len(seeds), len(label2id))
        )
        logger.info("Label diffusion (%s): %d queries, %d seeds, %d labels.",
                    self.aligner_name, len(items), len(seeds), len(label2id))
        with tempfile.TemporaryDirectory(prefix="label_diffusion_", dir=self.tmp_dir) as tmp:
            hits = self.aligner.all_vs_all_search(
                [(s, self.train_records[s]) for s in seeds], items, tmp, num_threads=num_threads
            )
        Q = homology_graph(
            len(seeds) + len(items),
            [(i, j, self.aligner.hit_similarity(hit)) for i, j, hit in hits],
            identity_cutoff=self.identity_cutoff,
        )
        return diffuse(initial, seed_labels, Q, lamda=self.lamda)
