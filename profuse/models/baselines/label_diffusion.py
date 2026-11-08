"""Homology-based label diffusion baseline (SPROF-GO / S2F).

Port of SPROF-GO's ``script/label_diffusion.py`` (Yuan et al., Brief.
Bioinform. 2023, https://github.com/biomed-AI/SPROF-GO, MIT licence), which
implements the S2F diffusion (Torres et al., Bioinformatics 2021):

1. DIAMOND-search the queries against the annotated reference set; reference
   hits above ``identity_cutoff`` become seeds.
2. Build a homology graph over seeds + queries from an all-vs-all DIAMOND
   search (edge weight = max sequence identity, self = 1).
3. Re-weight edges with the Jaccard similarity of neighbourhoods, normalise
   by degree and form the graph Laplacian ``L``.
4. Diffuse: ``F = (I + lambda * L)^-1 [Y_seeds; P_queries]`` and return the
   query rows. ``P_queries`` are prior scores (e.g. a model's predictions);
   without a prior they are zero and only seed labels are propagated.

Differences from the reference code: the graph diagonal is set to 1
explicitly (the original relies on DIAMOND self-hits), FASTA headers use
internal ids, and the query rows of ``(I + lambda * L)^-1`` come from sparse
LU solves instead of a full sparse inverse. The diffusion is transductive
over each prediction batch (``evaluate_dataset`` batches 5000 queries, the
same cap SPROF-GO's predict.py uses).
"""

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as ssp
from scipy.sparse.linalg import splu

from profuse.label_space import load_prediction_label_map, normalize_label2id
from profuse.models.baselines.diamond import DiamondBaseline
from profuse.models.baselines.utils import check_executable, run_command_with_error_handling

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------- #
# Diffusion algorithm
# ---------------------------------------------------------------------- #

def _write_fasta(path: str, ids: Sequence[str], seqs: Sequence[str]) -> None:
    with open(path, "w") as f:
        for pid, seq in zip(ids, seqs):
            f.write(f">{pid}\n{seq}\n")


def diamond_identity_hits(
    query_fasta: str,
    db_fasta: str,
    work_dir: str,
    *,
    diamond_exe: str = "diamond",
    sensitivity: str = "very-sensitive",
    max_target_seqs: Optional[int] = None,
    evalue: Optional[float] = None,
    threads: int = 0,
) -> List[Tuple[str, str, float]]:
    """Return (query_id, subject_id, identity in [0, 1]) for DIAMOND blastp hits.

    ``None`` for ``max_target_seqs`` / ``evalue`` keeps DIAMOND's defaults
    (25 / 0.001), as SPROF-GO does.
    """
    exe = check_executable(diamond_exe)
    db = os.path.join(work_dir, Path(db_fasta).stem + ".dmnd")
    out = os.path.join(work_dir, Path(query_fasta).stem + ".hits.tsv")
    run_command_with_error_handling(
        [exe, "makedb", "--in", db_fasta, "--db", db, "--quiet"],
        "build DIAMOND database for label diffusion",
    )
    cmd = [
        exe, "blastp",
        "--query", query_fasta,
        "--db", db,
        "--out", out,
        "--outfmt", "6", "qseqid", "sseqid", "pident",
        "--threads", str(threads if threads > 0 else (os.cpu_count() or 4)),
        "--quiet",
    ]
    if sensitivity != "default":
        cmd.append(f"--{sensitivity}")
    if max_target_seqs is not None:
        cmd.extend(["--max-target-seqs", str(max_target_seqs)])
    if evalue is not None:
        cmd.extend(["--evalue", str(evalue)])
    run_command_with_error_handling(cmd, "run DIAMOND search for label diffusion")

    hits = []
    with open(out) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3:
                hits.append((parts[0], parts[1], float(parts[2]) / 100.0))
    return hits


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

class LabelDiffusionBaseline(DiamondBaseline):
    """DIAMOND homology label diffusion, optionally on top of prior predictions.

    ``prior_predictions`` is a predictions CSV (protein_id, go_term_id, score),
    e.g. a neural model's test predictions; diffusion then runs in that
    model's label space (its ``*.go_terms_to_ids.json`` sidecar, or
    ``prior_label_map``), as in SPROF-GO. Without a prior the label space is
    the seeds' GO terms. Defaults follow SPROF-GO: --very-sensitive, DIAMOND's
    default 25 targets and e-value 1e-3, identity cutoff 0.1, lambda 1.
    """

    def __init__(
        self,
        lamda: float = 1.0,
        identity_cutoff: float = 0.1,
        prior_predictions: Optional[str] = None,
        prior_label_map: Optional[str] = None,
        min_score: float = 0.0,
        k: Optional[int] = 25,
        sensitivity: str = "very-sensitive",
        evalue_threshold: Optional[float] = 0.001,
        **kwargs,
    ):
        super().__init__(
            k=k,
            sensitivity=sensitivity,
            evalue_threshold=evalue_threshold,
            **kwargs,
        )
        self.lamda = float(lamda)
        self.identity_cutoff = float(identity_cutoff)
        self.prior_predictions = prior_predictions
        self.prior_label_map = prior_label_map
        self.min_score = float(min_score)
        self._prior: Optional[Tuple[Dict[str, int], Dict[str, Dict[int, float]]]] = None

    def _extra_config(self) -> Dict[str, Any]:
        return dict(
            lamda=self.lamda,
            identity_cutoff=self.identity_cutoff,
            prior_predictions=self.prior_predictions,
            prior_label_map=self.prior_label_map,
            min_score=self.min_score,
            sensitivity=self.sensitivity,
            diamond_exe=self.diamond_exe,
        )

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
        hits_by_query = self._run_batch_alignment_search(
            [{"protein_id": pid, "sequence": rec.sequence, "uid": rec.uid} for pid, rec in items],
            num_threads=num_threads,
        )
        seeds = sorted({
            hit["sseqid"]
            for hits in hits_by_query.values()
            for hit in hits
            if hit["pident"] / 100.0 > self.identity_cutoff
        })
        missing = [s for s in seeds if not getattr(self.train_records[s], "sequence", None)]
        if missing:
            raise ValueError(
                f"{len(missing)} reference records have no sequence (e.g. {missing[0]}); "
                "label diffusion needs reference sequences. Re-run mode=train_eval."
            )
        return seeds

    def _diffuse_with_seeds(
        self,
        items: List[Tuple[str, Any]],
        seeds: List[str],
        label2id: Dict[str, int],
        initial: np.ndarray,
        num_threads: int = 0,
    ) -> np.ndarray:
        """Seed labels, homology graph over seeds + queries (seeds first), diffusion."""
        rows, cols = [], []
        for i, s in enumerate(seeds):
            for t in self.train_records[s].get_go_terms():
                j = label2id.get(t)
                if j is not None:
                    rows.append(i)
                    cols.append(j)
        seed_labels = ssp.csr_matrix(
            (np.ones(len(rows)), (rows, cols)), shape=(len(seeds), len(label2id))
        )
        logger.info("Label diffusion: %d queries, %d seeds, %d labels.", len(items), len(seeds), len(label2id))

        node_names = [f"s{i}" for i in range(len(seeds))] + [f"q{i}" for i in range(len(items))]
        node_index = {name: i for i, name in enumerate(node_names)}
        with tempfile.TemporaryDirectory(prefix="label_diffusion_", dir=self.work_dir) as tmp:
            graph_fasta = os.path.join(tmp, "graph.fasta")
            _write_fasta(
                graph_fasta,
                node_names,
                [self.train_records[s].sequence for s in seeds] + [rec.sequence for _, rec in items],
            )
            hits = diamond_identity_hits(
                graph_fasta, graph_fasta, tmp,
                diamond_exe=self.diamond_exe,
                sensitivity=self.sensitivity,
                max_target_seqs=self.k,
                evalue=self.evalue_threshold,
                threads=num_threads,
            )
        Q = homology_graph(
            len(node_names),
            [(node_index[a], node_index[b], ident) for a, b, ident in hits],
            identity_cutoff=self.identity_cutoff,
        )
        return diffuse(initial, seed_labels, Q, lamda=self.lamda)
