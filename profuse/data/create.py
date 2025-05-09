import logging
from pathlib import Path
import pandas as pd

logger = logging.getLogger(__name__)

def create_uniprot_dataset(dataset_type: str, uniprot_path: Path, go_path : Path ,output_path: Path):
    """
    Create a curated dataset from downloaded data.
    
    Args:
        dataset_type: Type of dataset to create (e.g., 'pdb_ch')
        input_path: Path to input data directory (redundancy eliminated uniprot data)
        output_path: Path to save the created dataset (annotations file)
    """
    # Load uniprot data with filtered GO annotations, evidence codes and redundancy eliminated
    filtered_df = pd.read_csv(uniprot_path)

    # Load GO basic data
    go_basic_df = pd.read_csv(go_path)
    go_basic_dict = go_basic_df.set_index("GO_ID")[["Name", "Namespace"]].to_dict(orient="index")

    # Dictionary to store GO terms and names per namespace
    go_data = {
        "molecular_function": {"terms": [], "names": []},
        "biological_process": {"terms": [], "names": []},
        "cellular_component": {"terms": [], "names": []},
    }
    # Dictionary to store GO terms grouped by PDB
    pdb_dict = {}
    # Process each row in filtered GO annotations
    for _, row in filtered_df.iterrows():
        go_terms = str(row["GO ANNOTATIONS"]).split(";")
        pdb_entries = str(row["PDB-CHAIN"]).split(";") if pd.notna(row["PDB-CHAIN"]) else []  # Handle empty PDB column

        go_terms_by_namespace = {"molecular_function": [], "biological_process": [], "cellular_component": []}

        for go_id in go_terms:
            go_id = go_id.strip()
            if go_id in go_basic_dict:
                namespace = go_basic_dict[go_id]["Namespace"]
                go_name = go_basic_dict[go_id]["Name"]
                if namespace in go_data:
                    go_data[namespace]["terms"].append(go_id)
                    go_data[namespace]["names"].append(go_name)
                    go_terms_by_namespace[namespace].append(go_id)

        # Store GO terms for each PDB entry
        for pdb in pdb_entries:
            pdb = pdb.strip()
            if pdb:  # Ignore empty strings
                if pdb not in pdb_dict:
                    pdb_dict[pdb] = {"molecular_function": [], "biological_process": [], "cellular_component": []}
                for ns in go_terms_by_namespace:
                    pdb_dict[pdb][ns].extend(go_terms_by_namespace[ns])

    # Write to the TSV file in the desired format
    with open(output_path, "w") as f:
        for namespace, data in go_data.items():
            if data["terms"]:  # Ensure there's data to write
                f.write(f"### GO-terms ({namespace})\n")
                f.write("\t".join(data["terms"]) + "\n")
                f.write(f"### GO-names ({namespace})\n")
                f.write("\t".join(data["names"]) + "\n")
	# Add the PDB-chain section
        f.write("### PDB-chain\tGO-terms (molecular_function)\tGO-terms (biological_process)\tGO-terms (cellular_component)\n")

        # Write PDB GO term mappings
        for pdb, go_terms in pdb_dict.items():
            mf_terms = ",".join(go_terms["molecular_function"])
            bp_terms = ",".join(go_terms["biological_process"])
            cc_terms = ",".join(go_terms["cellular_component"])
            f.write(f"{pdb}\t{mf_terms}\t{bp_terms}\t{cc_terms}\n")

    print(f"Annotations file saved as {output_path}")

    # logger.info(f"Creating {dataset_type} dataset...")
    # TODO: Implement dataset creation logic
    
    # logger.info(f"Saving dataset to {output_path}")
    # TODO: Implement dataset saving 

