import pandas as pd
from sklearn.model_selection import train_test_split

def get_uniprot_id(input_csv):
    # extract the id's from csv data, return the ids list
    input_df = pd.read_csv(input_csv)
    input_ids = input_df["ID"].tolist()
    return input_ids

def temporal_split(previous_release_csv, new_release_csv, output_csv=None):
    # extract ids from csv files
    previous_release_ids = get_uniprot_id(previous_release_csv)
    new_release_ids = get_uniprot_id(new_release_csv)

    len_prev = len(previous_release_ids)
    len_new = len(new_release_ids)

    # Convert to sets for faster operations
    previous_set = set(previous_release_ids)
    new_set = set(new_release_ids)

    # Check for any new IDs
    new_only_ids = list(new_set - previous_set)
    if not new_only_ids:
        print("Stopping function: No new IDs added in the new release.")
        return None, len(previous_set), len(new_set)

    # Train data: IDs present in both releases
    train_ids = list(previous_set.intersection(new_set))

    # Test data: IDs only in the new release
    new_only_ids = list(new_set - previous_set)

    # Validation data: Subset of test data taken from the previous release
    test_ids, validation_ids = train_test_split(new_only_ids, test_size=0.1, random_state=42)
    validation_from_previous_release = list(previous_set - new_set)[:len(validation_ids)]
    validation_ids += validation_from_previous_release

    # Create a new DataFrame with only 'ID' and 'split type' columns and save it
    data = []
    data.extend((id_, "train") for id_ in train_ids)
    data.extend((id_, "test") for id_ in test_ids)
    data.extend((id_, "validation") for id_ in validation_ids)

    splitted_df = pd.DataFrame(data, columns=["ID", "split_type"])

    # Save the DataFrame to a CSV file if an output path is provided
    if output_csv:
        splitted_df.to_csv(output_csv, index=False)

    return output_csv, len_prev, len_new

if __name__ == "__main__":
    previous_release_csv = "/users/nazlican.aka/files_2024_04/filtered_go_annotations.csv"  # Replace with your actual input file name
    new_release_csv = "/users/nazlican.aka/files_2024_05/filtered_go_annotations.csv"
    output_csv, len_prev, len_new = temporal_split(previous_release_csv, new_release_csv)
    print(f"Temporal split done, csv file: {output_csv}.")

