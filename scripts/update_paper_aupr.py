#!/usr/bin/env python3
"""Fill missing AUPR values in paper.tex from results_w_aupr and warn on f/s mismatches."""

from __future__ import annotations

import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER_TEX = ROOT / "paper.tex"
RESULTS_AUPR = ROOT / "results_w_aupr"


def model_to_base_method(model: str) -> str | None:
    name = model.strip().lower()
    if name == "deepgocnn":
        return "deepgoplus"
    if name == "deepgocnn + esm1b":
        return "deepgoplus_w_esm1b"
    if name == "blast-knn":
        return "blastknn"
    if name == "diamond":
        return "diamond"
    if name == "mmseqs2":
        return "mmseqs2"
    return None


def method_candidates(base_method: str, support: str) -> list[str]:
    support = support.strip()
    out: list[str] = []

    if support == "-":
        if base_method == "deepgoplus":
            out.extend(["deepgoplus_vanilla_02032026", "deepgoplus_vanilla", "deepgoplus"])
        elif base_method == "deepgoplus_w_esm1b":
            out.extend(["deepgoplus_w_esm1b_vanilla", "deepgoplus_w_esm1b_vanilla_02032026"])
        else:
            out.append(base_method)
    else:
        if base_method == "deepgoplus":
            out.extend([f"deepgoplus_s{support}_02032026", f"deepgoplus_s{support}"])
        elif base_method == "deepgoplus_w_esm1b":
            out.extend([f"deepgoplus_w_esm1b_s{support}", f"deepgoplus_w_esm1b_s{support}_02032026"])
        else:
            out.append(f"{base_method}_s{support}")

    seen = set()
    uniq = []
    for x in out:
        if x not in seen:
            uniq.append(x)
            seen.add(x)
    return uniq


def read_best_metrics(dataset: str, method: str, aspect: str) -> dict[str, float] | None:
    csv_path = RESULTS_AUPR / dataset / method / aspect / "metrics_best.csv"
    if not csv_path.exists():
        return None

    with csv_path.open("r", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("best_metric") == "f":
                return {"f": float(row["f"]), "s": float(row["s"]), "aupr": float(row["aupr"])}
    return None


def resolve_metrics(dataset: str, base_method: str, support: str) -> tuple[str | None, dict[str, dict[str, float]]]:
    for method in method_candidates(base_method, support):
        mfo = read_best_metrics(dataset, method, "mfo")
        bpo = read_best_metrics(dataset, method, "bpo")
        cco = read_best_metrics(dataset, method, "cco")
        if mfo and bpo and cco:
            return method, {"mfo": mfo, "bpo": bpo, "cco": cco}
    return None, {}


def parse_aspect_line(line: str):
    # Expected form: & <f> & <s> & <aupr> [\\]
    m = re.match(r"^\s*&\s*([^&]+)\s*&\s*([^&]+)\s*&\s*(.*?)\s*(\\\\)?\s*$", line)
    if not m:
        return None
    return {
        "f": m.group(1).strip(),
        "s": m.group(2).strip(),
        "aupr": m.group(3).strip(),
        "has_slash": bool(m.group(4)),
    }


def fmt4(x: float) -> str:
    return f"{x:.4f}"


def close(a: float, b: float, tol: float = 1e-4) -> bool:
    return abs(a - b) <= tol


def main() -> int:
    lines = PAPER_TEX.read_text().splitlines()
    out = lines[:]

    dataset = None
    warnings: list[str] = []
    updates = 0

    i = 0
    while i < len(lines):
        line = lines[i]

        if "{\\textbf{CAFA3}}" in line:
            dataset = "cafa3"
            i += 1
            continue
        if "{\\textbf{Profuse-CAFA5}}" in line:
            dataset = "profuse-cafa5"
            i += 1
            continue

        if dataset is None:
            i += 1
            continue

        # Header line: <support> & <model>
        hdr = re.match(r"^\s*([^&]+?)\s*&\s*(.+?)\s*$", line)
        if not hdr:
            i += 1
            continue

        support = hdr.group(1).strip()
        model = hdr.group(2).strip()
        base_method = model_to_base_method(model)

        if base_method is None or support not in {"-", "10", "50"}:
            i += 1
            continue

        # Need 3 metric lines immediately after header
        if i + 3 >= len(lines):
            i += 1
            continue

        mfo_line = parse_aspect_line(lines[i + 1])
        bpo_line = parse_aspect_line(lines[i + 2])
        cco_line = parse_aspect_line(lines[i + 3])
        if not (mfo_line and bpo_line and cco_line):
            i += 1
            continue

        method, metrics = resolve_metrics(dataset, base_method, support)
        if not method:
            warnings.append(f"Missing source metrics for {dataset} | {support} | {model}")
            i += 1
            continue

        # Compare f/s and emit warnings
        for aspect, parsed in (("mfo", mfo_line), ("bpo", bpo_line), ("cco", cco_line)):
            paper_f = float(parsed["f"])
            paper_s = float(parsed["s"])
            src_f = metrics[aspect]["f"]
            src_s = metrics[aspect]["s"]
            if not close(paper_f, src_f):
                warnings.append(
                    f"F mismatch: {dataset} | {support} | {model} | {aspect.upper()} | paper={paper_f:.4f} source={src_f:.4f}"
                )
            if not close(paper_s, src_s):
                warnings.append(
                    f"S mismatch: {dataset} | {support} | {model} | {aspect.upper()} | paper={paper_s:.4f} source={src_s:.4f}"
                )

        # Fill missing AUPR placeholders only
        if mfo_line["aupr"] == "--" or bpo_line["aupr"] == "--" or cco_line["aupr"] == "--":
            out[i + 1] = f"& {mfo_line['f']} & {mfo_line['s']} & {fmt4(metrics['mfo']['aupr'])}"
            out[i + 2] = f"& {bpo_line['f']} & {bpo_line['s']} & {fmt4(metrics['bpo']['aupr'])}"
            out[i + 3] = f"& {cco_line['f']} & {cco_line['s']} & {fmt4(metrics['cco']['aupr'])} \\\\"
            updates += 1

        i += 1

    PAPER_TEX.write_text("\n".join(out) + "\n")

    print(f"Updated missing AUPR row groups: {updates}")
    if warnings:
        print("WARNINGS:")
        for w in warnings:
            print(f"- {w}")
    else:
        print("WARNINGS: none")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
