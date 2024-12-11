# test for constructing the filtered .dat file into a pandas dataframe (.csv)
import unittest
import pandas as pd

from filter_uniprot import parse_uniprot_dat_to_dataframe 

class TestDataIntegrity(unittest.TestCase):
    def setUp(self):
        """
        Set up file paths and load data for testing.
        """
        # file paths to the original .dat file and the generated .csv file.
        self.filtered_dat_file = "../files/filtered_annot.dat"  # path of the filtered .dat file.
        self.csv_file = "../files/filtered_go_annotations.csv"  # path of the generated .csv file.

        # extract proteins with GO annotations and evidence from the raw .dat file.
        self.extracted_df = parse_uniprot_dat_to_dataframe(self.filtered_dat_file)

        # load the .csv file into a pandas DataFrame.
        self.csv_df = pd.read_csv(self.csv_file)

    def test_columns_match(self):
        """
        Ensure that the columns in both DataFrames match.
        """
        self.assertListEqual(
            list(self.extracted_df.columns),
            list(self.csv_df.columns),
            "Columns in the .csv file do not match the extracted data.",
        )

    def test_data_content(self):
        """
        Ensure that the data content in the .csv matches the extracted data.
        """
        # Sort both DataFrames by ID for consistent comparison.
        extracted_sorted = self.extracted_df.sort_values(by="ID").reset_index(drop=True)
        csv_sorted = self.csv_df.sort_values(by="ID").reset_index(drop=True)

        # Ensure the DataFrames have the same shape.
        self.assertEqual(
            extracted_sorted.shape,
            csv_sorted.shape,
            "The DataFrames have different shapes.",
        )

        # Compare the content of the DataFrames.
        pd.testing.assert_frame_equal(
            extracted_sorted,
            csv_sorted,
            check_like=True,  # Allows column order to differ.
            obj="Data content mismatch between .csv and extracted data.",
        )

if __name__ == "__main__":
    unittest.main()