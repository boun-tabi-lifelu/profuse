#!/usr/bin/env python
"""Run every ensemble combiner / setting on real CAFA3 predictions, one aspect per call.

Scenarios (all members are FilePredictionEnsembleMember over existing prediction CSVs):
  het   ProteinCNN M4r seed 0 ("cnn") + DiamondScore on profuse labels ("diamond"):
        a dense member plus a sparse one, the DeepGOPlus-style case.
  seeds ProteinCNN M4r seeds 0, 1, 2: three dense, similar members.

Combiners come from the shipped profuse/conf/ensemble_combiner/*.yaml where one exists,
so the configs themselves are exercised. Most of these combiners and configs were removed
in c50452e because of this audit; re-running it needs the code at 5e1226c. Each variant writes
<out-dir>/<variant>/predictions_<ASPECT>.csv plus a line of score statistics.
"""

import json
import time
from pathlib import Path

import click as ck
import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

import profuse
from profuse.models.ensemble.base import (
    EnsembleModel,
    FilePredictionEnsembleMember,
    IdentityVetoWeightResolver,
    LogitMeanCombiner,
    PrimaryFallbackWeightResolver,
    WeightedSumCombiner,
)
from profuse.models.schema.inputs import BatchProteinInput

ROOT = Path("/cta/users/guludogan/profuse")
C = ROOT / "outputs" / "deepgocnn_comparison"
GO_OBO = ROOT / "data" / "benchmarks" / "cafa3" / "go.obo"
CONF = Path(profuse.__file__).parent / "conf" / "ensemble_combiner"
DGP_ALPHA = {"MFO": 0.55, "BPO": 0.59, "CCO": 0.46}


def cnn_csv(aspect, seed):
    return C / "proteincnn_full_preds" / f"proteincnn_rerun_min50_{aspect.lower()}_seed{seed}" / f"predictions_{aspect}.csv"


def diamond_csv(aspect):
    return C / "deepgoplus_ensemble" / "D2_diamondscore_unrestricted" / "csv" / f"predictions_{aspect}.csv"


def from_yaml(name, aspect, **overrides):
    cfg = OmegaConf.create({"ensemble_combiner": OmegaConf.load(CONF / f"{name}.yaml"),
                            "dataset": {"aspect": aspect}})
    for key, value in overrides.items():
        OmegaConf.update(cfg, f"ensemble_combiner.combiner.{key}", value)
    return instantiate(cfg.ensemble_combiner.combiner)


def variants(aspect):
    a = DGP_ALPHA[aspect]
    het, seeds = ("cnn", "diamond"), ("cnn0", "cnn1", "cnn2")
    # name -> (member names, member weights, combiner)
    return {
        "het_mean": (het, None, WeightedSumCombiner(normalize_weights=True, ignore_missing=False)),
        "het_weighted_sum_yaml": (het, None, from_yaml("weighted_sum", aspect)),
        "het_ignore_missing_eps1e-8": (het, None, WeightedSumCombiner(normalize_weights=True, ignore_missing=True, presence_eps=1e-8)),
        "het_deepgoplus_yaml": (het, None, from_yaml("deepgoplus", aspect, **{"weight_resolver.go_obo": str(GO_OBO)})),
        "het_alpha_ignore_missing_eps1e-8": (het, [1 - a, a], WeightedSumCombiner(normalize_weights=True, ignore_missing=True, presence_eps=1e-8)),
        "het_noisy_or_yaml": (het, None, from_yaml("noisy_or", aspect)),
        "het_max_yaml": (het, None, from_yaml("max", aspect)),
        "het_logit_mean": (het, None, LogitMeanCombiner(normalize_weights=True, ignore_missing=False)),
        "het_logit_mean_ignore_missing": (het, None, LogitMeanCombiner(normalize_weights=True, ignore_missing=True, presence_eps=1e-8)),
        "het_diamond_first_yaml": (het, None, from_yaml("diamond_first", aspect)),
        "het_primary_fallback": (het, None, WeightedSumCombiner(normalize_weights=True, weight_resolver=PrimaryFallbackWeightResolver("diamond"))),
        "seeds_mean": (seeds, None, WeightedSumCombiner(normalize_weights=True, ignore_missing=False)),
        "seeds_weighted_sum_yaml": (seeds, None, from_yaml("weighted_sum", aspect)),
        "seeds_logit_mean": (seeds, None, LogitMeanCombiner(normalize_weights=True, ignore_missing=False)),
        "seeds_noisy_or_yaml": (seeds, None, from_yaml("noisy_or", aspect)),
        "seeds_max_yaml": (seeds, None, from_yaml("max", aspect)),
    }


@ck.command()
@ck.option("--aspect", type=ck.Choice(["MFO", "BPO", "CCO"]), required=True)
@ck.option("--out-dir", required=True, type=ck.Path(path_type=Path))
@ck.option("--only", default=None, help="comma-separated variant names")
@ck.option("--batch-size", default=256)
def main(aspect, out_dir, only, batch_size):
    t0 = time.time()
    members = {
        "cnn": FilePredictionEnsembleMember("cnn", str(cnn_csv(aspect, 0))),
        "diamond": FilePredictionEnsembleMember("diamond", str(diamond_csv(aspect))),
        **{f"cnn{s}": FilePredictionEnsembleMember(f"cnn{s}", str(cnn_csv(aspect, s))) for s in (0, 1, 2)},
    }
    proteins = list(members["cnn"]._rows_by_protein)
    print(f"{aspect}: loaded members in {time.time() - t0:.0f} s, {len(proteins)} proteins", flush=True)

    # IdentityVeto with a single veto member must equal PrimaryFallback (checked, not evaluated).
    probe = [torch.rand(8, 5), torch.rand(8, 5) * (torch.rand(8, 1) > 0.5)]
    same = torch.equal(PrimaryFallbackWeightResolver("diamond").resolve(["cnn", "diamond"], [1.0, 1.0], probe),
                       IdentityVetoWeightResolver(["diamond"]).resolve(["cnn", "diamond"], [1.0, 1.0], probe))
    print(f"IdentityVeto(['diamond']) == PrimaryFallback('diamond'): {same}", flush=True)

    todo = variants(aspect)
    if only:
        todo = {k: v for k, v in todo.items() if k in only.split(",")}
    for name, (names, weights, combiner) in todo.items():
        out = out_dir / name / f"predictions_{aspect}.csv"
        if out.exists():
            continue
        t1 = time.time()
        ms = [members[n] for n in names]
        for m, w in zip(ms, weights or [1.0] * len(ms)):
            m.weight = float(w)
        ensemble = EnsembleModel(members=ms, combiner=combiner)
        n, lo, hi, n_nan, n_above1 = 0, np.inf, -np.inf, 0, 0
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            f.write(b"protein_id,go_term_id,score\n")
            for start in range(0, len(proteins), batch_size):
                ids = proteins[start:start + batch_size]
                triples = ensemble.predict(BatchProteinInput(protein_ids=ids), min_score=1e-12)
                s = np.fromiter((t.score for t in triples), dtype=np.float64, count=len(triples))
                n += len(s); n_nan += int(np.isnan(s).sum()); n_above1 += int((s > 1 + 1e-6).sum())
                if len(s):
                    lo, hi = min(lo, np.nanmin(s)), max(hi, np.nanmax(s))
                pacsv.write_csv(pa.table({
                    "protein_id": [t.protein_id for t in triples],
                    "go_term_id": [t.go_term_id for t in triples],
                    "score": pa.array(s.astype(np.float32)),
                }), f, pacsv.WriteOptions(include_header=False, quoting_style="none"))
        tmp.rename(out)
        stats = dict(variant=name, aspect=aspect, triples=n, min=float(lo), max=float(hi),
                     nan=n_nan, above_1=n_above1, seconds=round(time.time() - t1, 1))
        (out.parent / f"stats_{aspect}.json").write_text(json.dumps(stats))
        print(stats, flush=True)


if __name__ == "__main__":
    main()
