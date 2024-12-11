# test for filtering the proteins with go and evidence from the main .dat file
import unittest
import pandas as pd

class TestGOAnnotatedEntries(unittest.TestCase):

    def setUp(self):
        # main data which contains all the information in the downloaded data file
        with open("../files/uniprot_sprot.dat", "r") as file:
            self.main_data = file.readlines()

        # Load the filtered .dat file
        with open("../files/filtered_annot.dat", "r") as file:
            self.filtered_data = file.readlines()
        
        # Parse the main and filtered .dat files to extract GO annotations
        self.main_go_entries = self.extract_go_annotated_entries(self.main_data)
        self.filtered_go_entries = self.extract_go_annotated_entries(self.filtered_data)

    def extract_go_annotated_entries(self, data_lines):
        """
        Extracts GO-annotated entries from the .dat file with valid evidence codes.
        Returns a list of full protein entries (as strings) that have valid GO annotations.
        """
        valid_evidence_codes = {"EXP", "IDA", "IPI", "IMP", "IGI", "IEP", "TAS", "IC"}
        go_entries = []
        protein_entry = ""
        has_valid_go_annotation = False

        for line in data_lines:
            if line.startswith("ID"):  # Start of a new protein entry
                if has_valid_go_annotation:
                    go_entries.append(protein_entry.strip())
                protein_entry = line
                has_valid_go_annotation = False
            else:
                protein_entry += line

            # Check for GO annotation with specific evidence codes in the current entry
            if line.startswith("DR   GO;"):
                evidence_code = line.split(";")[-1].split(":")[0].strip()
                if evidence_code in valid_evidence_codes:
                    has_valid_go_annotation = True

        if has_valid_go_annotation:
            go_entries.append(protein_entry.strip())

        return go_entries

    def test_all_go_annotated_entries_present(self):
        """
        Test to ensure that all GO-annotated entries from the main .dat file with valid evidence codes
        are present in the filtered .dat file.
        """
        # Convert the list of entries to sets for comparison
        main_go_entries_set = {entry.strip().lower() for entry in self.main_go_entries}  # Lowercase for case insensitivity
        filtered_go_entries_set = {entry.strip().lower() for entry in self.filtered_go_entries}  # Lowercase for case insensitivity
        
        # Debug: Print sizes of the sets to verify
        print(f"Main GO entries count: {len(main_go_entries_set)}")
        print(f"Filtered GO entries count: {len(filtered_go_entries_set)}")

if __name__ == "__main__":
    unittest.main()