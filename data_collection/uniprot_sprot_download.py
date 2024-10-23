import os
import urllib.request
import tarfile

def download_and_extract_uniprot_release(release_date):
    base_url = "https://ftp.uniprot.org/pub/databases/uniprot/previous_releases/release-"
    tar_file_name = f"uniprot_sprot-only{release_date}.tar.gz"
    download_url = f"{base_url}{release_date}/knowledgebase/{tar_file_name}"

    # Create a folder for the release
    base_path = "/users/nazlican.aka/"  # Change the path according to your path name
    release_dir = os.path.join(base_path,f"uniprot_release_{release_date}")
    os.makedirs(release_dir, exist_ok=True)

    tar_file_path = os.path.join(base_path,release_dir, tar_file_name)
    fasta_file_name = "uniprot_sprot.fasta.gz"
    renamed_fasta_file_name = f"uniprot_sprot_{release_date}.fasta.gz"
    renamed_fasta_file_path = os.path.join(release_dir, renamed_fasta_file_name)

    # Step 1: Download the tar.gz file
    try:
        print(f"Downloading {tar_file_name} from {download_url}...")
        urllib.request.urlretrieve(download_url, tar_file_path)
        print(f"Downloaded {tar_file_name} to {tar_file_path}.")
    except Exception as e:
        print(f"Failed to download {tar_file_name}. Error: {e}")
        return

    # Step 2: Extract the .fasta.gz file from the tar.gz file
    try:
        print(f"Extracting {fasta_file_name} from {tar_file_path}...")
        with tarfile.open(tar_file_path, "r:gz") as tar:
            # Extract only the uniprot_sprot.fasta.gz file
            for member in tar.getmembers():
                if fasta_file_name in member.name:
                    member.name = os.path.basename(member.name)  # Prevent directory traversal issues
                    tar.extract(member, release_dir)
                    os.rename(os.path.join(release_dir, fasta_file_name), renamed_fasta_file_path)
                    print(f"Extracted and renamed {fasta_file_name} to {renamed_fasta_file_name}.")
                    break
            else:
                print(f"{fasta_file_name} not found in {tar_file_name}.")
    except Exception as e:
        print(f"Failed to extract {fasta_file_name}. Error: {e}")

    # Step 3: Delete the tar.gz file
    try:
        os.remove(tar_file_path)
        print(f"Deleted {tar_file_name}.")
    except Exception as e:
        print(f"Failed to delete {tar_file_name}. Error: {e}")

if __name__ == "__main__":
    release_date = "2024_04" # change the wanted release number here for future releases
    download_and_extract_uniprot_release(release_date)
