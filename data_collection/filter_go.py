def extract_proteins_with_go(input_file, output_file):
    with open(input_file, 'r') as infile, open(output_file, 'w') as outfile:
        protein_entry = ""
        has_go_annotation = False

        for line in infile:
            if line.startswith("ID"):  # Start of a new protein entry
                if has_go_annotation:
                    # Write the previous protein entry to the output file
                    outfile.write(protein_entry + "\n" + "-"*50 + "\n")
                
                # Reset for new entry
                protein_entry = line
                has_go_annotation = False
            else:
                protein_entry += line

            # Check for GO annotation in the current entry
            if line.startswith("DR   GO;"):
                has_go_annotation = True

        # Write the last entry if it has GO annotation
        if has_go_annotation:
            outfile.write(protein_entry + "\n" + "-"*50 + "\n")

# Main code
if __name__ == "__main__":
    input_file = "/Users/asligok/Downloads/uniprot_sprot-only2024_04/uniprot_sprot.dat"  # Replace with your actual input file name
    output_file = "/Users/asligok/Desktop/filtered_go.dat"
    extract_proteins_with_go(input_file, output_file)
    print(f"Proteins with GO annotations have been extracted to {output_file}.")
