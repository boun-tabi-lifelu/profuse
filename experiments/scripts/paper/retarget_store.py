"""Point a trained run's precomputed protein-embedding store at another store, without touching the run.

profuse.inference builds the model from the config.yaml next to the checkpoint, so a model trained on one
benchmark's embedding store (e.g. the CAFA3 residue-mean store) cannot read another benchmark's proteins. This writes
<out>/config.yaml, a copy of <model-dir>/config.yaml with model.featuriser.precomputed_cfg.{manifest_path, cache_dir,
local_dir} set to --store, and <out>/<model-filename>, a symlink to the original checkpoint. Pass <out> as
inference.model_dir. Same patch as experiments/scripts/meanpoolmlp/run_meanpoolmlp_cafa3_cafa5_drift.sh and
outputs/esm_mlp_clean/run_clean.py (C3 -> C5 transfer of the paper's Table 1).

usage: python experiments/scripts/paper/retarget_store.py --model-dir RUN/checkpoints --store STORE_DIR --out OUT_DIR
"""
import argparse
from pathlib import Path

from omegaconf import OmegaConf


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-dir", type=Path, required=True, help="directory with config.yaml and the checkpoint")
    ap.add_argument("--store", type=Path, required=True, help="protein-level store directory (with manifest.json)")
    ap.add_argument("--out", type=Path, required=True, help="directory to write the patched config and link to")
    ap.add_argument("--model-filename", default="best_model.ckpt")
    a = ap.parse_args()

    store = a.store.resolve()   # absolute, so the patched config does not depend on the working directory
    if not (store / "manifest.json").is_file():
        raise FileNotFoundError(f"{store}/manifest.json not found")
    cfg = OmegaConf.load(a.model_dir / "config.yaml")
    p = cfg.model.featuriser.precomputed_cfg
    old = p.manifest_path
    p.manifest_path, p.cache_dir, p.local_dir = f"{store}/manifest.json", str(store), str(store)
    a.out.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, a.out / "config.yaml")
    link = a.out / a.model_filename
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to((a.model_dir / a.model_filename).resolve())
    print(f"{a.out}: store {old} -> {store}/manifest.json; {a.model_filename} -> {link.resolve()}")


if __name__ == "__main__":
    main()
