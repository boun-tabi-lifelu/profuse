
from pathlib import Path
from profuse.evaluation.resource_resolution import load_dataset_for_ia, compute_ia_from_dataset_records

bench = Path("data/benchmarks/cafa3")   # change to cafa3 or cafa3_terms_gt_10 if needed
go_obo = bench / "go.obo"                           # use go-basic.obo if that is what your benchmark has

mgr = load_dataset_for_ia(dataset_ref=bench, go_obo_path=go_obo, download_if_missing=False)
train_records = mgr.get_split_records("train")
val_records = mgr.get_split_records("val")

train_records = train_records + val_records
out = compute_ia_from_dataset_records(
    records=train_records,
    go_obo_path=go_obo,
    valid_rel=("is_a", "part_of"),
    allow_orphans=True,
    output_path=bench / "IA_computed.txt",
)
print(out)
