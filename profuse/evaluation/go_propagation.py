from goatools.obo_parser import GODag

go_dag = GODag("/Users/nazlicanaka/Desktop/eval-esm/go-basic.obo")
# --- Function to propagate GO terms ---
def propagate_terms(go_terms, go_dag):
    """Return input GO terms + all their ancestors."""
    propagated = set(go_terms)
    for go_id in go_terms:
        if go_id in go_dag:
            propagated.update(go_dag[go_id].get_all_parents())
    return propagated

# --- Read ground truth annotations ---
def read_ground_truth(file_path):
    annotations = {}
    with open(file_path) as f:
        for line in f:
            protein, go_id = line.strip().split("\t")
            annotations.setdefault(protein, set()).add(go_id)
    return annotations

# --- Write propagated annotations ---
def write_propagated(annotations, output_file):
    with open(output_file, "w") as out:
        for protein, go_terms in annotations.items():
            for go_id in sorted(go_terms):
                out.write(f"{protein}\t{go_id}\n")

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    input_file = "/Users/nazlicanaka/Desktop/eval-esm/cc/ground_truth_70.tsv"
    output_file = "/Users/nazlicanaka/Desktop/eval-esm/cc/ground_truth_propagated_70.tsv"

    print("Reading ground truth...")
    gt_annotations = read_ground_truth(input_file)

    print("Propagating terms...")
    propagated_annotations = {
        protein: propagate_terms(go_terms, go_dag)
        for protein, go_terms in gt_annotations.items()
    }

    print(f"Writing propagated annotations to {output_file}...")
    write_propagated(propagated_annotations, output_file)
    print("✅ Done.")
