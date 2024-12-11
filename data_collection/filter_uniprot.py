import pandas as pd 
import numpy as np

def extract_proteins_with_go_and_evidence(input_file, output_file, evidence_codes):
    """
    Extracts protein entries with specified Gene Ontology (GO) annotations and evidence codes 
    from a UniProt `.dat` file and writes them to an output file.

    Parameters:
    ----------
    input_file : str
        Path to the input UniProt `.dat` file containing protein entries in text format.
        
    output_file : str
        Path to the output file where filtered protein entries will be written.
        
    evidence_codes : set of str
        A set of valid evidence codes (e.g., {"EXP", "IDA", "IPI", "IMP"}) to filter GO annotations.

    Returns:
    -------
    None
        This function does not return any value. It performs the following tasks:
            - Reads the input `.dat` file line by line.
            - Identifies protein entries (`ID` line starts a new entry).
            - Checks if the entry contains at least one GO annotation (`DR   GO;`) with a valid evidence code.
            - Writes valid protein entries to the output file, separated by dashed lines.

    Notes:
    -----
    - Protein entries in the input file are parsed based on the presence of `ID` and `DR   GO;` lines.
    - Evidence codes are extracted from the GO annotation line's last segment.
    - Ensure the input `.dat` file follows the UniProt format, or the parsing may fail.
    - Protein entries without valid GO annotations are skipped.

    Example:
    --------
    input:
        input_file = "../files/uniprot_sprot.dat"
        output_file = "../files/filtered_annot.dat"
        evidence_codes = {"EXP", "IDA", "IPI", "IMP", "IGI", "IEP", "TAS", "IC"}

    output:
        - Writes filtered protein entries with specified GO evidence codes to `filtered_annot.dat`.
    """

    with open(input_file, 'r') as infile, open(output_file, 'w') as outfile:
        protein_entry = ""
        has_valid_go_annotation = False

        for line in infile:
            if line.startswith("ID"):  # Start of a new protein entry
                if has_valid_go_annotation:
                    # Write the previous protein entry to the output file
                    outfile.write(protein_entry + "\n" + "-"*50 + "\n")
                
                # Reset for new entry
                protein_entry = line
                has_valid_go_annotation = False
            else:
                protein_entry += line

            # Check for GO annotation with specific evidence codes in the current entry
            if line.startswith("DR   GO;"):
                # Split the line and check if any valid evidence code is present
                evidence_code = line.split(";")[-1].split(":")[0].strip()
                if evidence_code in evidence_codes:
                    has_valid_go_annotation = True

        # Write the last entry if it has a valid GO annotation
        if has_valid_go_annotation:
            outfile.write(protein_entry + "\n" + "-"*50 + "\n")

def parse_uniprot_dat_to_dataframe(input_file):
    """
    Parses a UniProt `.dat` file and extracts key information, including IDs, AlphaFoldDB IDs, PDB Codes,
    GO annotations, evidence codes, sequences into a pandas DataFrame.

    Parameters:
    ----------
    input_file : str
        Path to the input UniProt `.dat` file.

    Returns:
    -------
    pd.DataFrame
        A pandas DataFrame containing the following columns:
        - ID: Accession ID of the protein.
        - AFDB: AlphaFoldDB ID (if present).
        - PDB: Semi-colon separated PDB IDs (if present).
        - GO ANNOTATIONS: Semi-colon separated GO annotations.
        - EVIDENCE CODES: Semi-colon separated evidence codes for the GO annotations.
        - SEQUENCE: The protein sequence without spaces or line breaks.
    
    Notes:
    -----
    - The function assumes the input file follows the UniProt `.dat` format.
    - Entries without AFDB structure will have "" (empty string) in the `PDB` column.
    - Entries without PDB code will have "" (empty string) in the `PDB` column.
    """
    # Initialize empty lists to store extracted information
    ids, afdb_ids, pdb_codes ,go_annotations, evidence_codes, sequences = [], [], [], [], [], []
    
    with open(input_file, 'r') as infile:
        protein_entry = ""
        entry_id = ""
        afdb_id = ""
        pdb_code_list = []
        go_annotation_list = []
        evidence_code_list = []
        sequence = ""
        
        for line in infile:
            if line.startswith("ID"):  # New entry starts here
                if protein_entry:  # Process the last entry if it exists
                    ids.append(entry_id)
                    afdb_ids.append(afdb_id)
                    pdb_codes.append("; ".join(pdb_code_list))
                    go_annotations.append("; ".join(go_annotation_list))
                    evidence_codes.append("; ".join(evidence_code_list))
                    sequences.append(sequence.replace(" ", "").replace("\n", ""))
                
                # Reset variables for the new entry
                protein_entry = line
                entry_id = ""
                afdb_id = ""
                pdb_code_list = []
                go_annotation_list = []
                evidence_code_list = []
                sequence = ""
                
            protein_entry += line
            
            # Get the ID (first accession ID after AC line)
            if line.startswith("AC") and not entry_id:
                entry_id = line.split()[1].replace(";", "")
                
            # Get the AlphaFoldDB ID if it exists
            if line.startswith("DR   AlphaFoldDB;"):
                afdb_id = line.split(";")[1].strip()
                
            # Get GO annotations and evidence codes
            if line.startswith("DR   GO;"):
                parts = line.split(";")
                go_annotation = parts[1].strip()
                evidence_code = parts[-1].split(":")[0].strip()
                
                go_annotation_list.append(go_annotation)
                evidence_code_list.append(evidence_code)

            # Get PDB code if it exists
            if line.startswith("DR   PDB;"):
                parts = line.split(";")
                pdb_code = line.split(";")[1].strip()
                pdb_code_list.append(pdb_code)
            
            # Capture the sequence information
            if line.startswith("SQ   SEQUENCE"):
                sequence = ""
            elif line.startswith("     "):  # Sequence lines start with spaces
                sequence += line.strip()
        
        # Append the last entry after the loop
        if protein_entry:
            ids.append(entry_id)
            afdb_ids.append(afdb_id)
            pdb_codes.append("; ".join(pdb_code_list))
            go_annotations.append("; ".join(go_annotation_list))
            evidence_codes.append("; ".join(evidence_code_list))
            sequences.append(sequence.replace(" ", "").replace("\n", ""))

    # Create a DataFrame
    data = {
        "ID": ids,
        "AFDB": afdb_ids,
        "PDB": pdb_codes,
        "GO ANNOTATIONS": go_annotations,
        "EVIDENCE CODES": evidence_codes,
        "SEQUENCE": sequences,
    }
    df = pd.DataFrame(data)
    
    df['AFDB'] = df['AFDB'].replace("", np.nan)
    df['PDB'] = df['PDB'].replace("", np.nan)
    return df

# Main code
if __name__ == "__main__":
    input_file = "../files/uniprot_sprot.dat"  # Replace with your actual input file name
    output_file = "../files/filtered_annot.dat"
    valid_evidence_codes = {"EXP", "IDA", "IPI", "IMP", "IGI", "IEP", "TAS", "IC"}
    extract_proteins_with_go_and_evidence(input_file, output_file,evidence_codes=valid_evidence_codes)
    print(f"Proteins with specified GO annotations and evidence codes have been extracted to {output_file}.")

   # creating the pandas df part
    df = parse_uniprot_dat_to_dataframe(output_file)
    output_csv = "../files/filtered_go_annotations.csv"
    df.to_csv(output_csv, index=False)
    print(f"Filtered data has been saved to {output_csv}.")