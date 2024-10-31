def extract_proteins_with_go_and_evidence(input_file, output_file):
    valid_evidence_codes = {"EXP", "IDA", "IPI", "IMP", "IGI", "IEP", "TAS", "IC"}
    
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
                if evidence_code in valid_evidence_codes:
                    has_valid_go_annotation = True

        # Write the last entry if it has a valid GO annotation
        if has_valid_go_annotation:
            outfile.write(protein_entry + "\n" + "-"*50 + "\n")

# Main code
if __name__ == "__main__":
    input_file = "/Users/asligok/Desktop/uniprot_sprot.dat"  # Replace with your actual input file name
    output_file = "/Users/asligok/Desktop/filtered_annot.dat"
    extract_proteins_with_go_and_evidence(input_file, output_file)
    print(f"Proteins with specified GO annotations and evidence codes have been extracted to {output_file}.")
