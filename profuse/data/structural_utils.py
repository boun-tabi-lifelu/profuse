from typing import Optional, Tuple, Union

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
