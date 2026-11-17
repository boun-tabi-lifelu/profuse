import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

from profuse.data.dataset import ProteinDataset
from profuse.data.structural_utils import build_uid_structure_symlink_dir
from profuse.models.baselines.alignment_based import AlignmentBasedBaseline
from profuse.models.baselines.utils import (
    check_executable,
    run_command_with_error_handling,
)

_VALID_SIMILARITY_METRICS = ("pident", "tm_score", "qtm_score")
# Foldseek output field that carries each similarity metric.
_SIMILARITY_FIELDS = {"tm_score": "alntmscore", "qtm_score": "qtmscore"}
_CUDA_DISABLED_VALUES = {"", "-1", "none", "void", "novisibledevices"}

logger = logging.getLogger(__name__)


class FoldseekBaseline(AlignmentBasedBaseline):
    """
    Foldseek-based baseline.

    This class matches the Foldseek CLI interface but deliberately does NOT
    implement how structures are collected from the ProteinDataset.

    You must provide:
      - db_input_dir: directory or file suitable for `foldseek createdb` for TRAIN structures
      - query_input_dir: directory containing query structure files, where each query
        is looked up as:  <query_input_dir>/<protein_id><structure_suffix>

    Example:
        db_input_dir = "/path/to/train_structures"        # contains train PDB/mmCIF
        query_input_dir = "/path/to/query_structures"     # contains test PDB/mmCIF
        structure_suffix = ".cif"  # or ".pdb"
    """

    def __init__(
        self,
        max_predictions: int = -1,
        scoring_scheme: str = "bitscore",
        k: int = 1000,
        coverage_threshold: Optional[float] = None,
        evalue_threshold: float = 1e-3,
        sensitivity: float = 9.5,
        foldseek_exe: str = "foldseek",
        outfmt: str = "query,target,evalue,bits,qcov,pident,qlen,tlen,alnlen,alntmscore,qtmscore",
        work_dir: str = "./models/baselines/foldseek",
        db_basename: str = "foldseek_db",
        db_input_dir: str | None = None,
        query_input_dir: str | None = None,
        structure_suffix: str = ".pdb",
        similarity_metric: str = "pident",
        use_gpu: Optional[bool] = None,
    ):
        """
        Args:
            max_predictions: Max GO terms to return.
            scoring_scheme: Name of scoring scheme (see scoring_schemes.py).
            k: Top-k hits to consider per query.
            coverage_threshold: Minimum query coverage (fraction, 0–1).
            evalue_threshold: E-value cutoff for Foldseek search.
            sensitivity: Foldseek -s parameter (float).
            foldseek_exe: Foldseek executable (default: "foldseek").
            outfmt: Foldseek --format-output string.  Must contain the fields
                    used by AlignmentHit.  Default includes ``alntmscore`` and
                    ``qtmscore`` so both TM-score variants are available.
            work_dir: Directory to store DB and tmp files.
            db_basename: Basename for Foldseek DB.
            db_input_dir: Path to structure collection for training DB.
                         This is passed to `foldseek createdb` as input.
            query_input_dir: Directory containing structure files for queries.
            structure_suffix: Suffix appended to protein_id for query structure
                              files, e.g. ".pdb" or ".cif".
            similarity_metric: Which metric max_similarity_to_train (and the
                               structural splits built on it) reports per hit.
                               ``"pident"`` (default) is the percent sequence identity
                               of the structural alignment, not a structural measure;
                               ``"tm_score"`` is Foldseek's alntmscore (0–1, normalised
                               by the alignment length, so high for short partial
                               alignments); ``"qtm_score"`` is Foldseek's qtmscore (0–1,
                               TM-score normalised by the query length), the usual
                               measure of structural novelty (TM-score < 0.5: no
                               same-fold template). The selected field must be in
                               *outfmt*. It does not change annotation transfer: the
                               TM-score scoring schemes use alntmscore.
            use_gpu: ``True`` forces ``--gpu 1``, ``False`` disables GPU,
                     and ``None`` auto-enables GPU when a CUDA device is visible.
        """
        if similarity_metric not in _VALID_SIMILARITY_METRICS:
            raise ValueError(
                f"similarity_metric must be one of {_VALID_SIMILARITY_METRICS}, "
                f"got '{similarity_metric}'."
            )

        super().__init__(
            max_predictions=max_predictions,
            scoring_scheme=scoring_scheme,
            k=k,
            coverage_threshold=coverage_threshold,
            evalue_threshold=evalue_threshold,
            work_dir=work_dir,
            db_basename=db_basename,
        )

        self.sensitivity = float(sensitivity)
        self.foldseek_exe = check_executable(foldseek_exe)
        self.outfmt = outfmt
        self.similarity_metric = similarity_metric
        self.use_gpu = self._resolve_use_gpu(use_gpu)
        self.search_db_path = self.db_path

        # The selected TM-score variant must be in the Foldseek output.
        field = _SIMILARITY_FIELDS.get(similarity_metric)
        if field is not None and field not in outfmt.split(","):
            raise ValueError(
                f"similarity_metric='{similarity_metric}' requires '{field}' to be present "
                f"in outfmt. Add '{field}' to the outfmt string."
            )

        self.db_input_dir = db_input_dir
        self.query_input_dir = query_input_dir
        self.structure_suffix = structure_suffix

        # Pre-compute field index map for TSV parsing
        self._outfmt_fields: List[str] = outfmt.split(",")
        self._field_idx: Dict[str, int] = {f: i for i, f in enumerate(self._outfmt_fields)}

    @staticmethod
    def _cuda_visible() -> bool:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible is not None:
            return visible.strip().lower() not in _CUDA_DISABLED_VALUES

        if os.path.exists("/dev/nvidia0") or os.path.exists("/dev/dxg"):
            return True

        nvidia_smi = shutil.which("nvidia-smi")
        if nvidia_smi is None:
            return False

        try:
            result = subprocess.run(
                [nvidia_smi, "-L"],
                check=False,
                capture_output=True,
                text=True,
            )
        except OSError:
            return False

        return result.returncode == 0 and bool(result.stdout.strip())

    def _resolve_use_gpu(self, requested: Optional[bool]) -> bool:
        if requested is not None:
            return bool(requested)

        enabled = self._cuda_visible()
        if enabled:
            logger.info("Foldseek GPU auto-enabled for %s", self.foldseek_exe)
        return enabled

    def build_search_command(
        self,
        query_db: str,
        target_db: str,
        aln_db: str,
        tmp_dir: str,
        *,
        max_seqs: int,
        num_threads: int = 0,
    ) -> List[str]:
        cmd = [
            self.foldseek_exe,
            "search",
            query_db,
            target_db,
            aln_db,
            tmp_dir,
            "-e",
            str(self.evalue_threshold),
            "-s",
            str(self.sensitivity),
            "--max-seqs",
            str(max_seqs),
            "-a",
        ]
        if num_threads and num_threads > 0:
            cmd.extend(["--threads", str(num_threads)])
        if self.use_gpu:
            cmd.extend(["--gpu", "1"])
        return cmd

    @staticmethod
    def _is_gpu_runtime_error(exc: Exception) -> bool:
        # Strip command lines from diagnostics so '--gpu 1' in the command text
        # does not trigger false-positive GPU runtime detection.
        msg = "\n".join(
            line for line in str(exc).lower().splitlines()
            if not line.lstrip().startswith("command:")
        )
        gpu_markers = (
            "cuda error",
            "cuda runtime",
            "cuda driver",
            "no cuda-capable device",
            "no cuda capable device",
            "device-side assert",
            "out of memory",
            "uncorrectable ecc",
            "ungapped prefilter matching step died",
        )
        return any(marker in msg for marker in gpu_markers)

    def _run_search_with_gpu_fallback(
        self,
        query_db: str,
        aln_db: str,
        tmp_search_dir: str,
        *,
        max_seqs: int,
        operation_name: str,
    ) -> None:
        cmd = self.build_search_command(
            query_db,
            self.search_db_path,
            aln_db,
            tmp_search_dir,
            max_seqs=max_seqs,
        )

        try:
            run_command_with_error_handling(cmd, operation_name)
            return
        except RuntimeError as exc:
            if not self.use_gpu or not self._is_gpu_runtime_error(exc):
                raise

            logger.warning(
                "Foldseek GPU search failed (%s). Falling back to CPU and retrying once.",
                operation_name,
            )
            self.use_gpu = False
            # CPU search does not require a padded target DB.
            self.search_db_path = self.db_path

            cpu_cmd = self.build_search_command(
                query_db,
                self.search_db_path,
                aln_db,
                tmp_search_dir,
                max_seqs=max_seqs,
            )
            run_command_with_error_handling(cpu_cmd, f"{operation_name} (CPU fallback)")

    def padded_db_path_for(self, db_path: str) -> str:
        return f"{db_path}_pad"

    def prepare_search_target_db(self, db_path: str, *, operation_name: str) -> str:
        if not self.use_gpu:
            return db_path

        padded_db_path = self.padded_db_path_for(db_path)
        run_command_with_error_handling(
            [self.foldseek_exe, "makepaddedseqdb", db_path, padded_db_path],
            operation_name,
        )
        return padded_db_path

    def _extra_config(self) -> Dict[str, Any]:
        return {
            "sensitivity": self.sensitivity,
            "foldseek_exe": self.foldseek_exe,
            "outfmt": self.outfmt,
            "db_input_dir": self.db_input_dir,
            "query_input_dir": self.query_input_dir,
            "structure_suffix": self.structure_suffix,
            "similarity_metric": self.similarity_metric,
            "use_gpu": self.use_gpu,
        }

    def restore_artifact(self, root: str) -> None:
        super().restore_artifact(root)
        padded_db_path = self.padded_db_path_for(self.db_path)
        if self.use_gpu and os.path.exists(padded_db_path):
            self.search_db_path = padded_db_path
        else:
            self.search_db_path = self.db_path

    def _resolve_similarity_field(self, metric: str) -> Optional[str]:
        field = _SIMILARITY_FIELDS.get(metric, metric)
        return field if field in self._field_idx else None

    # ------------------------------------------------------------------ #
    # Database creation
    # ------------------------------------------------------------------ #

    @staticmethod
    def _reset_link_dir(path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        for child in path.iterdir():
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)

    def _prepare_structure_dir(
        self,
        dataset: ProteinDataset,
        *,
        structures_dir: str | os.PathLike[str],
        out_dir: Path,
        structure_suffix: Optional[str],
        role: str,
    ) -> Tuple[str, int]:
        suffix = structure_suffix or self.structure_suffix
        self._reset_link_dir(out_dir)

        links = build_uid_structure_symlink_dir(
            dataset,
            Path(structures_dir),
            out_dir,
            suffix=suffix,
        )
        if not links:
            raise ValueError(
                f"FoldseekBaseline could not resolve any {role} structures from "
                f"{structures_dir!s}."
            )

        logger.info(
            "Prepared Foldseek %s structures: %d proteins -> %s",
            role,
            len(links),
            out_dir,
        )
        return str(out_dir), len(links)

    def prepare_training_structure_dir(
        self,
        train_data: ProteinDataset,
        *,
        structures_dir: str | os.PathLike[str],
        structure_suffix: Optional[str] = None,
        dir_name: str = "foldseek_train_structs",
    ) -> str:
        train_dir, _ = self._prepare_structure_dir(
            train_data,
            structures_dir=structures_dir,
            out_dir=Path(self.work_dir) / dir_name,
            structure_suffix=structure_suffix,
            role="train",
        )
        self.db_input_dir = train_dir
        self.structure_suffix = structure_suffix or self.structure_suffix
        return train_dir

    def prepare_query_structure_dir(
        self,
        query_data: ProteinDataset,
        *,
        structures_dir: str | os.PathLike[str],
        structure_suffix: Optional[str] = None,
        dir_name: str = "foldseek_query_structs",
    ) -> str:
        query_dir, _ = self._prepare_structure_dir(
            query_data,
            structures_dir=structures_dir,
            out_dir=Path(self.work_dir) / dir_name,
            structure_suffix=structure_suffix,
            role="query",
        )
        self.query_input_dir = query_dir
        self.structure_suffix = structure_suffix or self.structure_suffix
        return query_dir

    def prepare_dataset_structure_dirs(
        self,
        train_data: ProteinDataset,
        query_data: ProteinDataset,
        *,
        structures_dir: str | os.PathLike[str],
        structure_suffix: Optional[str] = None,
        train_dir_name: str = "foldseek_train_structs",
        query_dir_name: str = "foldseek_query_structs",
    ) -> Tuple[str, str]:
        train_dir = self.prepare_training_structure_dir(
            train_data,
            structures_dir=structures_dir,
            structure_suffix=structure_suffix,
            dir_name=train_dir_name,
        )
        query_dir = self.prepare_query_structure_dir(
            query_data,
            structures_dir=structures_dir,
            structure_suffix=structure_suffix,
            dir_name=query_dir_name,
        )
        return train_dir, query_dir

    def _build_database(self, train_data: ProteinDataset) -> None:
        """
        Build Foldseek database from training structures.

        NOTE:
            We do NOT derive structures from `train_data` here.
            Instead, you must set `self.db_input_dir` to something Foldseek
            can consume (e.g., a directory with PDB/mmCIF files, or a fasta/struct list).

            Command used:
                foldseek createdb <db_input_dir> <db_path>
        """
        if self.db_input_dir is None:
            raise RuntimeError(
                "FoldseekBaseline requires `db_input_dir` to be set to a directory "
                "or file that Foldseek can index. "
                "Example: a directory of PDB/mmCIF files for the training set."
            )

        run_command_with_error_handling(
            [
                self.foldseek_exe,
                "createdb",
                self.db_input_dir,
                self.db_path,
            ],
            "create Foldseek database",
        )
        self.search_db_path = self.prepare_search_target_db(
            self.db_path,
            operation_name="create padded Foldseek database",
        )

    # ------------------------------------------------------------------ #
    # TSV row → hit dict
    # ------------------------------------------------------------------ #

    def _parse_hit_row(self, parts: List[str], query_id: str) -> Optional[Dict[str, Any]]:
        """
        Parse one TSV row output by ``foldseek convertalis`` into a raw hit dict.

        Returns ``None`` if the row is malformed or is a self-hit.
        """
        idx = self._field_idx
        n = len(self._outfmt_fields)
        if len(parts) < n:
            return None

        try:
            qseqid = parts[idx["query"]]
            sseqid = parts[idx["target"]]

            if sseqid == query_id:
                return None  # skip self-hit

            hit: Dict[str, Any] = {
                "qseqid": qseqid,
                "sseqid": sseqid,
                "bitscore": float(parts[idx["bits"]]),
                "evalue": float(parts[idx["evalue"]]),
                "pident": float(parts[idx["pident"]]),   # already 0–100
                "qcovs": float(parts[idx["qcov"]]),       # already 0–100
                "qlen": int(parts[idx["qlen"]]),
                "slen": int(parts[idx["tlen"]]),
                "length": int(parts[idx["alnlen"]]),
                "tm_score": float(parts[idx["alntmscore"]]) if "alntmscore" in idx else None,
            }
        except (ValueError, KeyError):
            return None

        # Coverage filter (threshold is in 0–1 range, qcovs is 0–100)
        if self.coverage_threshold is not None:
            if hit["qcovs"] < self.coverage_threshold * 100.0:
                return None

        return hit

    # ------------------------------------------------------------------ #
    # Alignment search
    # ------------------------------------------------------------------ #

    def _run_alignment_search(self, query_seq: str, query_id: str) -> List[Dict[str, Any]]:
        """
        Run Foldseek search for a single query protein.

        NOTE:
            `query_seq` is unused here; we rely entirely on structures.
            The query structure is expected at:
                <query_input_dir>/<query_id><structure_suffix>

            Command sequence:
                foldseek createdb <query_struct> <query_db>
                foldseek search   <query_db> <db_path> <aln_db> <tmp_dir> -e ... -s ...
                foldseek convertalis <query_db> <db_path> <aln_db> result.tsv --format-output <outfmt>
        """
        if self.query_input_dir is None:
            raise RuntimeError(
                "FoldseekBaseline requires `query_input_dir` to be set to a directory "
                "containing query structure files named '<protein_id><structure_suffix>'."
            )

        query_struct = os.path.join(self.query_input_dir, f"{query_id}{self.structure_suffix}")
        if not os.path.exists(query_struct):
            raise FileNotFoundError(
                f"Foldseek query structure for '{query_id}' not found at {query_struct}"
            )

        tmp = tempfile.mkdtemp(prefix=f"foldseek_{query_id}_", dir=self.work_dir)

        query_db = os.path.join(tmp, "query_db")
        aln_db = os.path.join(tmp, "aln_db")
        result_tsv = os.path.join(tmp, "result.tsv")

        try:
            # 1) Create query DB
            run_command_with_error_handling(
                [self.foldseek_exe, "createdb", query_struct, query_db],
                "create Foldseek query DB",
            )

            # 2) Search
            tmp_search_dir = os.path.join(tmp, "tmp")
            os.makedirs(tmp_search_dir, exist_ok=True)

            self._run_search_with_gpu_fallback(
                query_db,
                aln_db,
                tmp_search_dir,
                max_seqs=self.k + 10,
                operation_name="Foldseek search",
            )

            # 3) Convert alignments → TSV
            run_command_with_error_handling(
                [
                    self.foldseek_exe,
                    "convertalis",
                    query_db,
                    self.search_db_path,
                    aln_db,
                    result_tsv,
                    "--format-output", self.outfmt,
                ],
                "Foldseek convertalis",
            )

            hits: List[Dict[str, Any]] = []

            if os.path.exists(result_tsv):
                with open(result_tsv) as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        hit = self._parse_hit_row(line.split("\t"), query_id)
                        if hit is not None:
                            hits.append(hit)

            return hits

        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def _run_batch_alignment_search(
        self,
        query_input_dir: str,
        query_ids: set[str],
        *,
        num_threads: int = 0,
    ) -> Dict[str, List[Dict[str, Any]]]:
        if not os.path.isdir(query_input_dir):
            raise FileNotFoundError(
                f"Foldseek query input directory not found: {query_input_dir}"
            )

        hits_by_query: Dict[str, List[Dict[str, Any]]] = {
            qid: [] for qid in query_ids
        }
        tmp = tempfile.mkdtemp(prefix="foldseek_batch_", dir=self.work_dir)

        query_db = os.path.join(tmp, "query_db")
        aln_db = os.path.join(tmp, "aln_db")
        result_tsv = os.path.join(tmp, "result.tsv")
        tmp_search_dir = os.path.join(tmp, "tmp")

        try:
            run_command_with_error_handling(
                [self.foldseek_exe, "createdb", query_input_dir, query_db],
                "create Foldseek batch query DB",
            )

            os.makedirs(tmp_search_dir, exist_ok=True)
            run_command_with_error_handling(
                self.build_search_command(
                    query_db,
                    self.search_db_path,
                    aln_db,
                    tmp_search_dir,
                    max_seqs=self.k + 10,
                    num_threads=num_threads,
                ),
                "Foldseek batch search",
            )

            run_command_with_error_handling(
                [
                    self.foldseek_exe,
                    "convertalis",
                    query_db,
                    self.search_db_path,
                    aln_db,
                    result_tsv,
                    "--format-output",
                    self.outfmt,
                ],
                "Foldseek batch convertalis",
            )

            if not os.path.exists(result_tsv):
                return hits_by_query

            with open(result_tsv) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue

                    parts = line.split("\t")
                    query_idx = self._field_idx.get("query")
                    query_id = parts[query_idx] if query_idx is not None and len(parts) > query_idx else ""
                    hit = self._parse_hit_row(parts, query_id=query_id)
                    if hit is None:
                        continue

                    qid = hit["qseqid"]
                    if qid in hits_by_query:
                        hits_by_query[qid].append(hit)

            return hits_by_query
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    # ------------------------------------------------------------------ #
    # Tool-agnostic searches (see AlignmentBasedBaseline)
    # ------------------------------------------------------------------ #

    def hit_similarity(self, hit: Dict[str, Any]) -> float:
        """``alntmscore`` when ``similarity_metric='tm_score'``, else percent identity / 100."""
        if self.similarity_metric == "tm_score":
            return float(hit["tm_score"])
        return super().hit_similarity(hit)

    def search_batch(
        self, items: List[Tuple[str, Any]], num_threads: int = 0
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Search the items' structures (``query_input_dir/<protein_id><suffix>``)."""
        if self.query_input_dir is None:
            raise RuntimeError(
                "FoldseekBaseline requires `query_input_dir` to be set before batched search."
            )
        return self._run_batch_alignment_search(
            self.query_input_dir, {pid for pid, _ in items}, num_threads=num_threads
        )

    def all_vs_all_search(
        self,
        references: List[Tuple[str, Any]],
        queries: List[Tuple[str, Any]],
        work_dir: str,
        num_threads: int = 0,
    ) -> List[Tuple[int, int, Dict[str, Any]]]:
        """Structure version of ``AlignmentBasedBaseline.all_vs_all_search``.

        Reference structures are read from ``db_input_dir/<id><suffix>`` and query
        structures from ``query_input_dir/<protein_id><suffix>``.
        """
        sources = (("r", self.db_input_dir, references), ("q", self.query_input_dir, queries))
        for role, src_dir, _ in sources:
            if src_dir is None or not os.path.isdir(src_dir):
                raise RuntimeError(
                    f"Foldseek all-vs-all search needs a structure directory for the "
                    f"{'reference' if role == 'r' else 'query'} proteins, got {src_dir!r}."
                )

        node_dir = Path(work_dir) / "structures"
        node_dir.mkdir(parents=True, exist_ok=True)
        names: List[str] = []
        for prefix, src_dir, pairs in sources:
            for i, (pid, _) in enumerate(pairs):
                src = Path(src_dir) / f"{pid}{self.structure_suffix}"
                if not src.exists():
                    raise FileNotFoundError(f"Foldseek structure for '{pid}' not found at {src}")
                name = f"{prefix}{i}"
                (node_dir / f"{name}{self.structure_suffix}").symlink_to(src.resolve())
                names.append(name)

        graph = self.copy_with_work_dir(
            work_dir, db_input_dir=str(node_dir), query_input_dir=str(node_dir)
        )
        graph._build_database(None)
        hits = graph.search_batch([(name, None) for name in names], num_threads=num_threads)
        index = {name: i for i, name in enumerate(names)}
        return [(index[h["qseqid"]], index[h["sseqid"]], h) for hs in hits.values() for h in hs]

    def predict_batch_with_scores(
        self, items: List[Tuple[str, Any]], num_threads: int = 0
    ) -> List[Tuple[str, str, float]]:
        if not items:
            return []

        if self.query_input_dir is None:
            raise RuntimeError(
                "FoldseekBaseline requires `query_input_dir` to be set before "
                "batched prediction."
            )

        self.ensure_train_records_loaded()

        query_ids = {pid for pid, _ in items}
        hits_by_query = self._run_batch_alignment_search(
            self.query_input_dir,
            query_ids,
            num_threads=num_threads,
        )

        total_hits = sum(len(hits) for hits in hits_by_query.values())
        queries_with_hits = sum(1 for hits in hits_by_query.values() if hits)
        logger.info(
            "Foldseek batch search: %d queries, %d with hits, %d total hits",
            len(items),
            queries_with_hits,
            total_hits,
        )

        results: List[Tuple[str, str, float]] = []
        for pid, rec in items:
            raw_hits = hits_by_query.get(pid, [])
            if not raw_hits:
                continue

            hits = self._convert_hits(raw_hits)
            if not hits:
                continue

            if self.scoring_scheme_name == "best_hit":
                top = hits[0]
                go_terms = self.train_records[top.sseqid].get_go_terms()
                if self.max_predictions is not None and self.max_predictions >= 0:
                    go_terms = go_terms[: self.max_predictions]
                for go_term in go_terms:
                    results.append((rec.uid, go_term, 1.0))
            else:
                term_scores = self._score(hits)
                for ts in term_scores:
                    results.append((rec.uid, ts.term, ts.score))

        logger.info("Generated %d Foldseek batch predictions", len(results))
        return results

    def max_similarity_to_train(
        self,
        test_data: ProteinDataset,
        metric: str = "pident",
        *,
        num_workers: int = 1,
        default: float = 0.0,
    ) -> Dict[str, float]:
        similarity_field = self._resolve_similarity_field(metric)
        if similarity_field is None and metric in _SIMILARITY_FIELDS:
            # Without the field in outfmt the per-query fallback finds no value for this
            # TM-score variant on any hit, so every protein would silently get `default`.
            raise ValueError(
                f"Foldseek outfmt '{self.outfmt}' has no field for similarity metric '{metric}'. "
                f"Add '{_SIMILARITY_FIELDS[metric]}' to the outfmt string."
            )
        if similarity_field is None or self.query_input_dir is None:
            return super().max_similarity_to_train(
                test_data,
                metric=metric,
                num_workers=num_workers,
                default=default,
            )

        if self.train_records is None or len(self.train_records) == 0:
            raise ValueError("Model not trained yet. Call train().")

        items = list(test_data.records.items())
        if not items:
            return {}

        out: Dict[str, float] = {pid: float(default) for pid, _ in items}
        tmp = tempfile.mkdtemp(prefix="foldseek_batch_", dir=self.work_dir)

        query_db = os.path.join(tmp, "query_db")
        aln_db = os.path.join(tmp, "aln_db")
        result_tsv = os.path.join(tmp, "result.tsv")
        tmp_search_dir = os.path.join(tmp, "tmp")

        try:
            run_command_with_error_handling(
                [self.foldseek_exe, "createdb", self.query_input_dir, query_db],
                "create Foldseek batch query DB",
            )

            os.makedirs(tmp_search_dir, exist_ok=True)
            self._run_search_with_gpu_fallback(
                query_db,
                aln_db,
                tmp_search_dir,
                max_seqs=self.k + 10,
                operation_name="Foldseek batch search",
            )

            run_command_with_error_handling(
                [
                    self.foldseek_exe,
                    "convertalis",
                    query_db,
                    self.search_db_path,
                    aln_db,
                    result_tsv,
                    "--format-output",
                    self.outfmt,
                ],
                "Foldseek batch convertalis",
            )

            if not os.path.exists(result_tsv):
                return out

            similarity_idx = self._field_idx[similarity_field]
            query_idx = self._field_idx["query"]
            target_idx = self._field_idx["target"]
            n_fields = len(self._outfmt_fields)

            with open(result_tsv) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split("\t")
                    if len(parts) < n_fields:
                        continue

                    qid = parts[query_idx]
                    tid = parts[target_idx]
                    if qid not in out or qid == tid or tid not in self.train_records:
                        continue

                    try:
                        score = float(parts[similarity_idx])
                    except ValueError:
                        continue

                    if score > out[qid]:
                        out[qid] = score

            return out
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
