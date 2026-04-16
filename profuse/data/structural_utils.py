from typing import Optional, Tuple, Union, List
import os
import collections
import pandas as pd
import torch
from torch_geometric.data import Data
from profuse.data.dataset import ProteinDataset

import re
from pathlib import Path
from typing import Optional, Union, List, Dict

import numpy as np

from graphein.protein.resi_atoms import PROTEIN_ATOMS, STANDARD_AMINO_ACID_MAPPING_1_TO_3, STANDARD_AMINO_ACID_MAPPING_3_TO_1
from graphein.protein.tensor.io import protein_df_to_tensor
from graphein.protein.tensor.data import (
    get_sequence,
    get_residue_id,
    residue_type_tensor,
    protein_df_to_chain_tensor,
)

from  graphein.protein.graphs import (
    deprotonate_structure,
    filter_hetatms,
    remove_insertions,
    select_chains,
    sort_dataframe,
)

_FLOAT_RE = re.compile(r"[-+]?\d*\.\d+(?:[Ee][-+]?\d+)?|[-+]?\d+(?:[Ee][-+]?\d+)?")

def check_foldseek():
    """Check if Foldseek is available in PATH."""
    import shutil
    if not shutil.which('foldseek'):
        raise RuntimeError(
            "Foldseek not found in PATH. Please install it following the instructions at:\n"
            "https://github.com/boun-tabi-lifelu/profuse#installing-foldseek"
        )
    
def _method_rank(m: str) -> int:
    # higher is better
    if m == "x-ray":
        return 3
    if m == "em":
        return 2
    if m == "nmr":
        return 1
    return 0

def _source_rank(src: Optional[str]) -> int:
    # prefer experimental over predicted
    s = (src or "").lower()
    if s == "pdb":
        return 2
    if s == "afdb":
        return 1
    return 0

def _effective_coverage(s) -> float:
    from profuse.data.dataset import StructureInfo
    
    if s.coverage is not None:
        try:
            return float(s.coverage)
        except Exception:
            pass
    # fallback via start/end
    try:
        L = int(s.length or 0)
        st = int(s.metadata.get("start", 0) or 0)
        en = int(s.metadata.get("end", 0) or 0)
        if L > 0 and en >= st >= 1:
            return max(0.0, min(1.0, (min(L, en) - max(1, st) + 1) / float(L)))
    except Exception:
        pass
    # AFDB typically covers full sequence
    if (s.source or "").lower() == "afdb" and s.length:
        return 1.0
    return 0.0

def _effective_resolution(s) -> float:
    from profuse.data.dataset import StructureInfo
    
    # lower is better; missing is penalized
    if s.resolution is not None:
        try:
            return float(s.resolution)
        except Exception:
            pass
    # AFDB has no physical resolution: penalize to let PDB win if comparable
    if (s.source or "").lower() == "afdb":
        return 99.0
    return 50.0

def _identity_ok(s, thresh: float = 0.90) -> bool:
    from profuse.data.dataset import StructureInfo
    
    """
    Accept identity >= thresh.
    Looks for 'identity' or 'seq_identity' in metadata.
    Supports 0..1 or 0..100 scales.
    If identity missing, we treat as unknown and **do not** block selection.
    """
    meta = getattr(s, "metadata", {}) or {}
    raw: Optional[Union[int, float, str]] = meta.get("identity", meta.get("seq_identity"))
    if raw is None:
        return True  # unknown → don't block
    try:
        val = float(raw)
        if val > 1.0:
            val = val / 100.0
        return val >= thresh
    except Exception:
        return True  # unreadable → don't block

def _passes_hard_requirements(s,
                              min_cov: float = 0.70,
                              require_identity: bool = True) -> bool:
    from profuse.data.dataset import StructureInfo
    
    if _effective_coverage(s) < min_cov:
        return False
    return _identity_ok(s, 0.90) if require_identity else True

def _score_structure(key: str, s) -> Tuple[float, float, int, int, int, str]:
    from profuse.data.dataset import StructureInfo
    
    """
    Higher tuple wins in max(). Order:
      coverage ↑, -resolution ↑ (i.e., resolution ↓), method rank ↑, source rank ↑, chain bonus ↑, stable key
    """
    cov = _effective_coverage(s)
    res = _effective_resolution(s)
    mrk = _method_rank(s.method or "")
    srk = _source_rank(s.source)
    chain_bonus = 1 if (getattr(s, "chain", None)) else 0
    # stable last tie-breaker
    return (cov, -res, mrk, srk, chain_bonus, f"{s.source}:{s.structure_id}:{s.chain or ''}:{key}")




def _safe_int(s: str, default: int = 0) -> int:
    s = (s or "").strip()
    if not s:
        return default
    try:
        return int(s)
    except Exception:
        # sometimes residue numbers can be weird; do best-effort
        m = re.search(r"[-+]?\d+", s)
        return int(m.group(0)) if m else default


def _safe_float(s: str, default: float = np.nan) -> float:
    s = (s or "").strip()
    if not s:
        return default
    try:
        return float(s)
    except Exception:
        return default


def _parse_xyz_occup_bfac(line: str) -> tuple[float, float, float, float, float]:
    """
    Try fixed columns first; if that fails (e.g., glued floats), regex-extract floats
    starting around the coordinate region.
    """
    # PDB standard columns:
    # x: 31-38 (0-based 30:38)
    # y: 39-46 (38:46)
    # z: 47-54 (46:54)
    # occupancy: 55-60 (54:60)
    # bfactor: 61-66 (60:66)
    x = _safe_float(line[30:38], default=np.nan)
    y = _safe_float(line[38:46], default=np.nan)
    z = _safe_float(line[46:54], default=np.nan)
    occ = _safe_float(line[54:60], default=np.nan)
    bfac = _safe_float(line[60:66], default=np.nan)

    # If any coord is NaN, fall back to regex extraction from the coordinate region onward
    if np.isnan(x) or np.isnan(y) or np.isnan(z):
        # start near where coords should begin
        tail = line[30:]
        nums = _FLOAT_RE.findall(tail)
        # Expect at least x,y,z; occ & bfac optional
        if len(nums) >= 3:
            x = float(nums[0])
            y = float(nums[1])
            z = float(nums[2])
        if len(nums) >= 4:
            occ = float(nums[3])
        if len(nums) >= 5:
            bfac = float(nums[4])

    return x, y, z, occ, bfac


def _unique_preserve_order(values: List[str]) -> List[str]:
    seen: set[str] = set()
    ordered: List[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered


def _structure_name_candidates(struct_info) -> List[str]:
    structure_id = str(getattr(struct_info, "structure_id", "") or "").strip()
    chain = str(getattr(struct_info, "chain", "") or "").strip()
    file_key = str(getattr(struct_info, "file_key", "") or "").strip()

    candidates: List[str] = []
    if file_key:
        candidates.append(file_key)

    if structure_id:
        head = structure_id.split("_")[0]
        candidates.extend([structure_id, head])
        if chain:
            candidates.extend(
                [
                    f"{structure_id}_{chain}",
                    f"{structure_id}-{chain}",
                    f"{head}_{chain}",
                    f"{head}-{chain}",
                ]
            )

    expanded: List[str] = []
    for candidate in candidates:
        expanded.append(candidate)
        lowered = candidate.lower()
        uppered = candidate.upper()
        if lowered != candidate:
            expanded.append(lowered)
        if uppered != candidate and uppered != lowered:
            expanded.append(uppered)
    return _unique_preserve_order([c for c in expanded if c])


def resolve_structure_file_path(
    struct_info,
    structures_dir: Union[Path, os.PathLike, str, set[Path], set[str]],
    prefer_exts: tuple[str, ...] = (".cif", ".mmcif", ".pdb", ".bcif"),
) -> Optional[Path]:
    """
    Resolve a structure file path for one StructureInfo.

    Resolution order:
    1) explicit `path`
    2) `file_key`
    3) `structure_id` / chain-derived filenames

    `structures_dir` may be either:
    - a directory containing structure files
    - a precomputed set of available file paths or stems
    """
    candidates: List[Path] = []
    seen: set[Path] = set()
    available_paths: Optional[set[Path]] = None
    available_names: Optional[set[str]] = None

    if isinstance(structures_dir, (set, frozenset)):
        available_paths = set()
        available_names = set()
        for item in structures_dir:
            path_obj = Path(os.fspath(item)).expanduser()
            available_paths.add(path_obj)
            available_names.add(path_obj.name)
            available_names.add(path_obj.stem)
    else:
        structures_dir = Path(os.fspath(structures_dir)).expanduser()

    def _add(path: Path) -> None:
        if path in seen:
            return
        seen.add(path)
        candidates.append(path)

    raw_path = getattr(struct_info, "path", None)
    if raw_path:
        path_obj = Path(os.fspath(raw_path)).expanduser()
        _add(path_obj)
        if available_paths is None and not path_obj.is_absolute():
            _add(structures_dir / path_obj)
        if available_paths is None:
            _add(structures_dir / path_obj.name)

    for candidate_name in _structure_name_candidates(struct_info):
        candidate_path = Path(candidate_name)
        if candidate_path.suffix:
            if available_paths is None:
                _add(structures_dir / candidate_path.name)
            else:
                _add(candidate_path)
            continue
        for ext in prefer_exts:
            if available_paths is None:
                _add(structures_dir / f"{candidate_name}{ext}")
            else:
                _add(Path(f"{candidate_name}{ext}"))

    for candidate in candidates:
        if available_paths is None:
            if candidate.exists():
                return candidate
            continue
        if (
            candidate in available_paths
            or candidate.name in available_names
            or candidate.stem in available_names
        ):
            return candidate

    return None


def read_pdb_to_dataframe_robust(
    path: Union[str, os.PathLike],
    model_index: int = 1,
) -> pd.DataFrame:
    """
    Robust PDB -> DataFrame reader that tolerates malformed coordinate fields
    and properly handles insertion codes.

    Returns columns compatible with your downstream helpers:
    record_name, atom_number, atom_name, alt_loc, residue_name, chain_id,
    residue_number, insertion, x_coord, y_coord, z_coord, occupancy, b_factor,
    element_symbol, charge, model_idx
    """
    path = os.fspath(path)
    text = Path(path).read_text(errors="replace").splitlines()

    rows = []
    current_model = 1
    seen_model_records = False

    for line in text:
        if not line:
            continue

        rec = line[0:6].strip()

        if rec == "MODEL":
            seen_model_records = True
            current_model = _safe_int(line[10:14], default=current_model)
            continue
        if rec == "ENDMDL":
            continue

        if rec not in ("ATOM", "HETATM"):
            continue

        # If MODEL records exist, filter by model_index; if not, treat as model 1
        model_idx = current_model if seen_model_records else 1
        if model_idx != model_index:
            continue

        # Fixed-width fields (best effort)
        atom_number = _safe_int(line[6:11], default=0)
        atom_name = line[12:16].strip()  # includes e.g. "CA"
        alt_loc = line[16:17].strip()
        residue_name = line[17:20].strip()
        chain_id = line[21:22].strip()  # 1-char
        residue_number = _safe_int(line[22:26], default=0)
        insertion = line[26:27].strip()  # insertion code (your "d"!)
        x, y, z, occ, bfac = _parse_xyz_occup_bfac(line)
        element_symbol = line[76:78].strip() if len(line) >= 78 else ""
        charge = line[78:80].strip() if len(line) >= 80 else ""

        # Drop truly broken coords (still NaN after repair)
        if np.isnan(x) or np.isnan(y) or np.isnan(z):
            continue

        rows.append(
            {
                "record_name": rec,
                "atom_number": atom_number,
                "atom_name": atom_name,
                "alt_loc": alt_loc,
                "residue_name": residue_name,
                "residue_name_1letter": STANDARD_AMINO_ACID_MAPPING_3_TO_1.get(residue_name.upper(), "X"),
                "chain_id": chain_id if chain_id else "?",  # keep non-empty
                "residue_number": residue_number,
                "insertion": insertion if insertion else "",

                "x_coord": float(x),
                "y_coord": float(y),
                "z_coord": float(z),
                "occupancy": float(occ) if not np.isnan(occ) else 1.0,
                "b_factor": float(bfac) if not np.isnan(bfac) else 0.0,

                "element_symbol": element_symbol,
                "charge": charge,
                "model_idx": model_idx,
            }
        )

    if not rows:
        raise ValueError(f"No ATOM/HETATM parsed from {path} (model_index={model_index})")

    df = pd.DataFrame(rows)

    # Match your typical dtypes (avoid numpy.object_ surprises)
    df["atom_number"] = df["atom_number"].astype(np.int32, copy=False)
    df["residue_number"] = df["residue_number"].astype(np.int32, copy=False)
    df["model_idx"] = df["model_idx"].astype(np.int32, copy=False)
    for c in ("x_coord", "y_coord", "z_coord", "occupancy", "b_factor"):
        df[c] = df[c].astype(np.float32, copy=False)
    # print(f"Robustly parsed {len(df)} atoms from {path} (model_index={model_index})")
    return df



def sequence_and_residue_idx_from_df(
    df: pd.DataFrame,
    rid: List[str],
    *,
    add_x_for_gaps: bool = True,
    keep_insertions: bool = True,

) -> Tuple[str, torch.LongTensor]:
    """
    Build:
      - ESM-ready sequence string, inserting 'X' for missing residue_number gaps
      - residue_idx: LongTensor[n_residues], mapping each residue (node) to its 0-based
        position in that sequence (after inserting X).

    """
    if len(rid) == 0:
        return "", torch.empty((0,), dtype=torch.long)

    # Build a residue-level table keyed by residue_id, keeping the first occurrence
    # (df is atom-level; each residue_id appears multiple times)
    # We want values aligned to rid order.
    cols_needed = ["residue_id", "chain_id", "residue_number", "residue_name"]
    missing_cols = [c for c in cols_needed if c not in df.columns]
    if missing_cols:
        raise ValueError(f"df missing required columns: {missing_cols}")

    cols = cols_needed + (["insertion"] if "insertion" in df.columns else [])

    res_tbl = (
        df.loc[:, cols]
        .drop_duplicates(subset=["residue_id"], keep="first")
        .set_index("residue_id")
    )

    # Ensure all rid exist in df
    missing = [r for r in rid if r not in res_tbl.index]
    if missing:
        raise ValueError(
            f"{len(missing)} residue_id entries from get_residue_id(df) not found in residue table. "
            f"First missing: {missing[0]!r}"
        )

    chain_ids = res_tbl.loc[rid, "chain_id"].astype(str).tolist()
    resseqs = res_tbl.loc[rid, "residue_number"].astype(int).tolist()
    res3s = res_tbl.loc[rid, "residue_name"].astype(str).str.upper().tolist()
    # If insertion is missing, treat as empty insertion everywhere
    if "insertion" in res_tbl.columns:
        icodes = res_tbl.loc[rid, "insertion"].fillna("").astype(str).tolist()
    else:
        icodes = [""] * len(rid)

    seq_chars: List[str] = []
    residue_idx = torch.empty((len(rid),), dtype=torch.long)

    prev_chain: Optional[str] = None
    prev_resseq: Optional[int] = None

    for i, (ch, resseq, res3, icode) in enumerate(zip(chain_ids, resseqs, res3s, icodes)):
        # Handle chain boundary: optionally insert leading X up to start_resseq for that chain
        if not keep_insertions and icode.strip() != "": # Skip inserted residues if you don't want them in the ESM sequence # (then you must also skip the node; typically not what you want). raise ValueError( "keep_insertions=False would drop nodes. " "If you want to keep nodes, keep_insertions should be True." )
            raise ValueError(
                "keep_insertions=False would drop nodes. If you want to keep nodes, keep_insertions should be True."
            )
        # Insert internal gaps within a chain
        if add_x_for_gaps and prev_resseq is not None and ch == prev_chain:
            gap = resseq - prev_resseq - 1
            if gap > 0:
                seq_chars.extend(["X"] * gap)

        # Node -> sequence position after any X insertions
        residue_idx[i] = len(seq_chars)

        aa1 = STANDARD_AMINO_ACID_MAPPING_3_TO_1.get(res3, "X")
        seq_chars.append(aa1)

        prev_chain = ch
        prev_resseq = resseq

    return "".join(seq_chars), residue_idx

def protein_to_pyg(
    path: Optional[Union[str, os.PathLike]] = None,
    pdb_code: Optional[str] = None,
    uniprot_id: Optional[str] = None,
    df: Optional[pd.DataFrame] = None,
    chain_selection: Union[str, List[str]] = "all",
    deprotonate: bool = True,
    keep_insertions: bool = True,
    keep_hets: List[str] = [],
    model_index: int = 1,
    atom_types: List[str] = PROTEIN_ATOMS,
    remove_nonstandard: bool = True,
    store_het: bool = False,
    store_bfactor: bool = False,
    fill_value_coords: float = 1e-5,
    force_chain_selection: bool = True,
    add_x_for_gaps: bool = True,
    max_sequence_length: Optional[int] = None, 
) -> Data:
    # TODO: unify with your existing protein_to_pyg, or at least share chain selection, het filtering, etc. logic.
    # ID logic: keep exactly your behavior
    if path is not None:
        base = os.path.splitext(os.fspath(path))[0].split("/")[-1]
        id = base
    elif pdb_code is not None:
        id = pdb_code + ("_" + "".join(chain_selection) if chain_selection != "all" else "")
    elif uniprot_id is not None:
        id = uniprot_id + ("_" + "".join(chain_selection) if chain_selection != "all" else "")
    else:
        id = None

    # READ STRUCTURE
    if df is None:
        if path is not None:
            # robust PDB parsing (no biopandas)
            df_orig = read_pdb_to_dataframe_robust(path=path, model_index=model_index)
        else:
            # keeping functionality for pdb_code/uniprot_id:
            # if you still want these without biopandas, you need a downloader.
            # If you already have cpdb.parse in your env, you can keep it here.
            raise ValueError("For robust mode, please pass `path=...` (local PDB).")

    # chain selection
    if chain_selection != "all":
        if isinstance(chain_selection, str):
            chain_selection = [chain_selection]
        df = select_chains(df_orig, chain_selection)
        # print(f"{path} After chain selection ({chain_selection}), {len(df)} atoms remain.")
    
    if len(df) == 0 and len(chain_selection[0]) > 1 and force_chain_selection:
        df = df_orig.copy()
    # print(f"{path} After alternative chain selection ({chain_selection}), {len(df)} atoms remain.")

    if deprotonate:
        df = deprotonate_structure(df)
        # print(f"{path} After deprotonation, {len(df)} atoms remain.")

    if not keep_insertions:
        df = remove_insertions(df)
        # print(f"{path} After removing insertions, {len(df)} atoms remain.")

    # keep hets
    hets = filter_hetatms(df, keep_hets=keep_hets)

    if store_het:
        hetatms = df.loc[df.record_name == "HETATM"]
        all_hets = list(set(hetatms.residue_name))
        het_data = collections.defaultdict(dict)
        for het in all_hets:
            sub = hetatms.loc[hetatms.residue_name == het]
            het_data[het]["coords"] = torch.tensor(sub[["x_coord","y_coord","z_coord"]].values, dtype=torch.float32)
            het_data[het]["atoms"] = sub["atom_name"].values
            het_data[het]["residue_number"] = torch.tensor(sub["residue_number"].values, dtype=torch.int64)
            het_data[het]["element_symbol"] = sub["element_symbol"].values

    # Filter to ATOM for main chain, then append selected hets
    df = df.loc[df.record_name == "ATOM"]
    # print(f"{path} After filtering to ATOM records, {len(df)} atoms remain.")

    if remove_nonstandard:
        df = df.loc[df.residue_name.isin(STANDARD_AMINO_ACID_MAPPING_1_TO_3.values())]
        # print(f"{path} After removing nonstandard residues, {len(df)} atoms remain.")
    df = pd.concat([df] + hets, ignore_index=True)
    df = sort_dataframe(df)


    df["residue_id"] = (
        df["chain_id"] + ":" + df["residue_name"] + ":" + df["residue_number"].astype(str)
    )

    if keep_insertions:
        if "insertion" in df.columns:
            df["residue_id"] = df["residue_id"] + ":" + df["insertion"].fillna("").astype(str)
        else:
            # keep the trailing ":" style if that’s what downstream expects
            df["residue_id"] = df["residue_id"] + ":"

    rid = get_residue_id(df) 
    seq, residue_idx = sequence_and_residue_idx_from_df(
            df,
            rid,
            add_x_for_gaps=add_x_for_gaps,
            keep_insertions=keep_insertions,
    )
    if max_sequence_length is not None:
        maxL = int(max_sequence_length)
        # truncate the sequence that model will see; this is important for models which has a max input length (e.g. 1024)
        if len(seq) > maxL:
            seq = seq[:maxL]

        # IMPORTANT: any node mapping beyond maxL-1 becomes invalid (-1)
        residue_idx = residue_idx.clone()
        residue_idx[residue_idx >= maxL] = -1


    out = Data(
        coords=protein_df_to_tensor(df, atoms_to_keep=atom_types, fill_value=fill_value_coords),
        sequence=seq,                
        id=id,
        residue_id=rid,
        chains=protein_df_to_chain_tensor(df),
        residue_idx=residue_idx,      # <-- node -> seq position
    )
    
    out.hetatms = [het_data] if store_het else []
    
    if store_bfactor:
        residue_bfactors = df.groupby("residue_id")["b_factor"].mean(numeric_only=True)
        out.bfactor = torch.from_numpy(residue_bfactors.values.astype(np.float32)) if store_bfactor else None
    return out


def build_uid_structure_symlink_dir(
    dataset: ProteinDataset,
    structures_dir: Path,
    out_dir: Path,
    suffix: str = ".cif",
    prefer_exts: tuple[str, ...] = (".cif", ".mmcif", ".pdb", ".bcif"),
) -> Dict[str, Path]:
    """
    Create symlinks like:
      out_dir/<uid><suffix> -> resolved structure file path

    Returns: uid -> symlink path (only for uids where mapping exists)
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    uid_to_link: Dict[str, Path] = {}

    for uid, rec in dataset.records.items():
        if not getattr(rec, "structures", None):
            continue

        # pick first available structure file
        chosen: Optional[Path] = None
        for struct_info in rec.structures.values():
            chosen = resolve_structure_file_path(
                struct_info,
                structures_dir,
                prefer_exts=prefer_exts,
            )
            if chosen is not None:
                break

        if chosen is None:
            continue

        link_path = out_dir / f"{uid}{suffix}"
        if link_path.exists() or link_path.is_symlink():
            try:
                link_path.unlink()
            except Exception:
                pass

        os.symlink(str(chosen.resolve()), str(link_path))
        uid_to_link[uid] = link_path

    return uid_to_link


def cluster_union_find(
    ids: List[str],
    sim_pairs: List[Tuple[str, str, float]],
    threshold: float,
) -> Tuple[Dict[str, int], Dict[int, List[str]]]:
    """
    Union-Find clustering: two proteins end up in the same cluster
    when their similarity >= threshold.
    Returns (uid2cluster, cluster2uids).
    """
    parent: Dict[str, str] = {uid: uid for uid in ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: str, y: str) -> None:
        px, py = find(x), find(y)
        if px != py:
            parent[px] = py

    id_set = set(ids)
    for qid, tid, sim in sim_pairs:
        if qid in id_set and tid in id_set and sim >= threshold:
            union(qid, tid)

    uid2cluster: Dict[str, int] = {}
    root2cid: Dict[str, int] = {}
    cid = 0
    for uid in ids:
        root = find(uid)
        if root not in root2cid:
            root2cid[root] = cid
            cid += 1
        uid2cluster[uid] = root2cid[root]

    cluster2uids: Dict[int, List[str]] = {}
    for uid, c in uid2cluster.items():
        cluster2uids.setdefault(c, []).append(uid)

    return uid2cluster, cluster2uids
