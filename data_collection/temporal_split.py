import pandas as pd
from sklearn.model_selection import train_test_split


def get_uniprot_id(input_csv):
    """
    Extract UniProt IDs from a CSV file.

    Args:
        input_csv (str): Path to the input CSV file containing an 'ID' column.

    Returns:
        list: List of IDs extracted from the input CSV file.
    """
    input_df = pd.read_csv(input_csv)
    input_ids = input_df["ID"].tolist()
    return input_ids


def temporal_split(previous_release_csv, new_release_csv, output_csv=None):
    """
    Perform a temporal split of GO annotations between two releases of protein data.

    Args:
        previous_release_csv (str): Path to the CSV file for the previous release.
        new_release_csv (str): Path to the CSV file for the new release.
        output_csv (str, optional): Path to save the resulting split CSV. Default is None.

    Returns:
        tuple: (output_csv, len_prev, len_new)
            - output_csv (str or None): Path to the saved CSV file, if specified.
            - len_prev (int): Number of IDs in the previous release.
            - len_new (int): Number of IDs in the new release.
    """
    previous_release_ids = get_uniprot_id(previous_release_csv)
    new_release_ids = get_uniprot_id(new_release_csv)

    len_prev = len(previous_release_ids)
    len_new = len(new_release_ids)

    previous_set = set(previous_release_ids)
    new_set = set(new_release_ids)

    # Identify overlapping IDs and new annotations for training and testing
    common_ids = previous_set.intersection(new_set)

    # Create mappings of GO annotations to their respective IDs
    previous_data = pd.read_csv(previous_release_csv).set_index("ID")
    new_data = pd.read_csv(new_release_csv).set_index("ID")

    train_data = []
    test_data = []

    for protein_id in common_ids:
        prev_annotations = previous_data.loc[protein_id, "GO ANNOTATIONS"] if protein_id in previous_data.index else ""
        new_annotations = new_data.loc[protein_id, "GO ANNOTATIONS"] if protein_id in new_data.index else ""

        prev_annotations = set(prev_annotations.split(",")) if pd.notna(prev_annotations) else set()
        new_annotations = set(new_annotations.split(",")) if pd.notna(new_annotations) else set()

        # Train set contains previous annotations
        train_annotations = prev_annotations
        # Test set contains new annotations not in the train set
        test_annotations = new_annotations - prev_annotations

        for term in train_annotations:
            train_data.append((protein_id, term, "train"))

        for term in test_annotations:
            test_data.append((protein_id, term, "test"))

    # Combine train and test data
    combined_data = train_data + test_data

    # Convert to DataFrame
    splitted_df = pd.DataFrame(combined_data, columns=["ID", "GO_term", "split_type"])

    # Save the DataFrame to a CSV file if an output path is provided
    if output_csv:
        splitted_df.to_csv(output_csv, index=False)

    return output_csv, len_prev, len_new

if __name__ == "__main__":
    previous_release_csv = "~/uniprot_release_2019_09/filtered_go_annotations.csv"  # Replace with your actual input file name
    new_release_csv = "~/uniprot_release_2024_06/filtered_go_annotations.csv"
    output_csv = "~/temporal_2024_06_2019_09.csv"

    # Run temporal split and print results
    output_csv, len_prev, len_new = temporal_split(previous_release_csv, new_release_csv, output_csv)
    print(f"Temporal split done. Output saved to: {output_csv}. Previous release count: {len_prev}. New release count: {len_new}.")

# Test functionality
def test_temporal_split():
    """Test temporal_split function with example data."""
    prev_data = {
        "ID": ["A", "B", "C"],
        "GO_terms": ["P,R,S", "R,T", "U"]
    }
    new_data = {
        "ID": ["A", "B", "C"],
        "GO_terms": ["P,R,S,T,X,Y", "R,T,X", "U"]
    }

    pd.DataFrame(prev_data).to_csv("prev_test.csv", index=False)
    pd.DataFrame(new_data).to_csv("new_test.csv", index=False)

    output_csv, len_prev, len_new = temporal_split("prev_test.csv", "new_test.csv", "test_output.csv")
    assert len_prev == 3
    assert len_new == 3

    output_df = pd.read_csv("test_output.csv")
    assert len(output_df[(output_df["split_type"] == "train") & (output_df["GO_term"] == "P")]) > 0
    assert len(output_df[(output_df["split_type"] == "test") & (output_df["GO_term"] == "T")]) > 0

    print("Test passed!")

#test_temporal_split()