"""Write label-space-free copies of the published LatentFusion GO-ablation configs into configs/.

The runs in this directory train from models_go/<run>/checkpoints/config.yaml (the published runs' own configs):
composing from the current model configs does not reproduce them (fusion widths, cosine scoring, logit scale,
per-term bias, no scheduler). Those files also embed the min10 label space. This script keeps everything else and
only drops the vocabulary (label2id/id2label, or the learnt index's term2id, which train.py refills from the
runtime label map) and the bceclass pos_weight array (recomputed from the training labels), and ties the
label-space sizes to ${dataset.num_classes}, which train.py fills in. Use a
written config with `python -m profuse.train --config-path configs --config-name <run>` plus the dataset overrides.

usage: python strip_published_configs.py /path/to/models_go
"""
import sys
from pathlib import Path

from omegaconf import OmegaConf

OUT = Path(__file__).resolve().parent / "configs"
REPRESENTATIONS = ["anc2vec", "precomputed", "sbert"]
OBJECTIVES = ["bce", "bceclass"]
ASPECTS = ["bpo", "cco", "mfo"]
SIZE = "${dataset.num_classes}"


def strip(cfg):
    model = cfg.model
    for key in ("label2id", "id2label"):
        if key in model:
            del model[key]
    if OmegaConf.select(model, "go_featuriser.term2id") is not None and "OneHotGOFeaturizer" in model.go_featuriser._target_:
        model.go_featuriser.term2id = None
    if OmegaConf.select(model, "go_encoder.num_embeddings") is not None:
        model.go_encoder.num_embeddings = SIZE
    model.fusion.term_bias_num_terms = SIZE
    model.head.input_dim = SIZE
    model.head.output_dim = SIZE
    cfg.objective.num_classes = SIZE
    if "pos_weight" in cfg.objective:  # bceclass: recomputed from the training labels when null
        cfg.objective.pos_weight = None
    cfg.dataset.num_classes = None
    cfg.dataset.label_map_path = None
    return cfg


def main(models_go: Path):
    OUT.mkdir(exist_ok=True)
    for rep in REPRESENTATIONS:
        for obj in OBJECTIVES:
            for aspect in ASPECTS:
                run = f"go_protein_go_fusion_{rep}_{obj}_{aspect}"
                cfg = OmegaConf.load(models_go / run / "checkpoints" / "config.yaml")
                OmegaConf.save(strip(cfg), OUT / f"{run}.yaml")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
