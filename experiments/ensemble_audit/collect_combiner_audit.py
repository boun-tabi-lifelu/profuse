#!/usr/bin/env python
"""Table of the combiner audit: Fmax (profuse default settings, unrestricted CAFA3 GT) per
variant and aspect, next to the single members, plus the output score statistics."""

import json
from pathlib import Path

import pandas as pd

ROOT = Path("/cta/users/guludogan/profuse")
O = ROOT / "outputs" / "ensemble_audit" / "combiners"
C = ROOT / "outputs" / "deepgocnn_comparison"
ASPECTS = ["MFO", "BPO", "CCO"]

SINGLES = {  # label -> results.csv (profuse / default / unrestricted rows)
    "ProteinCNN M4r seed 0 (cnn, cnn0)": C / "eval" / "M4r_proteincnn_rerun_min50" / "results.csv",
    "ProteinCNN M4r seed 1 (cnn1)": C / "eval" / "M4r_proteincnn_rerun_min50_seed1" / "results.csv",
    "ProteinCNN M4r seed 2 (cnn2)": C / "eval" / "M4r_proteincnn_rerun_min50_seed2" / "results.csv",
    "DiamondScore, profuse labels (diamond)": C / "deepgoplus_ensemble" / "D2_diamondscore_unrestricted" / "results.csv",
}


def single_fmax(path):
    r = pd.read_csv(path)
    r = r[(r.evaluator == "profuse") & (r.setting == "default") & (r["gt"] == "unrestricted")]
    return r.set_index("aspect").fmax.to_dict()


def variant_fmax(vdir):
    out = {}
    for a in ASPECTS:
        best = vdir / "eval" / a / "metrics_best.csv"
        if best.exists():
            m = pd.read_csv(best)
            m = m[m.ns == a] if "ns" in m.columns else m
            out[a] = float(m[m.best_metric == "f"].iloc[0]["f"])
    return out


def fmt(d):
    return " / ".join(f"{d[a]:.3f}" if a in d else "–" for a in ASPECTS)


def main():
    rows = [("single", k, fmt(single_fmax(p)), "") for k, p in SINGLES.items()]
    for vdir in sorted(p for p in O.iterdir() if p.is_dir() and p.name != "logs"):
        stats = [json.loads(s.read_text()) for s in sorted(vdir.glob("stats_*.json"))]
        note = "; ".join(f"{s['aspect']} {s['triples']:,} scores in [{s['min']:.3g}, {s['max']:.3g}]" for s in stats)
        rows.append(("het" if vdir.name.startswith("het") else "seeds" if vdir.name.startswith("seeds") else "other",
                     vdir.name, fmt(variant_fmax(vdir)), note))
    print("| scenario | variant | Fmax MFO / BPO / CCO | output scores |")
    print("|---|---|---|---|")
    for r in rows:
        print("| " + " | ".join(r) + " |")


if __name__ == "__main__":
    main()
