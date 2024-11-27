import os
import urllib.request
import tarfile

def download_and_extract_uniprot_release(release_date):
    """
        Downloads and extracts a specified UniProt release archive from the UniProt FTP server.

        Parameters:
        ----------
        release_date : str
            The release date of the UniProt database in the format 'YYYY_MM'.
            Example: '2024_04' represents the April 2024 release.

        Returns:
        -------
        None
            This function does not return any value. It performs the following tasks:
                - Downloads the release archive (`.tar.gz` format) from the UniProt FTP server.
                - Extracts the relevant data file (`uniprot_sprot.dat.gz`).
                - Renames the extracted data file for clarity.
                - Deletes the downloaded archive to save space.

        Notes:
        -----
        - Ensure that the `release_date` matches the release version available on the UniProt FTP server.
        - The function creates a folder named `uniprot_release_<release_date>` to store the extracted file.
        - The base path `/users/nazlican.aka/` should be updated to reflect the appropriate directory on your system.
        - If any errors occur during download, extraction, or file deletion, they will be printed to the console.

        Example:
        --------
        input:
            release_date = "2024_04"

        output:
            - Downloads and extracts the file to `/users/nazlican.aka/uniprot_release_2024_04/`.

    """
    base_url = "https://ftp.uniprot.org/pub/databases/uniprot/previous_releases/release-"
    tar_file_name = f"uniprot_sprot-only{release_date}.tar.gz"
    download_url = f"{base_url}{release_date}/knowledgebase/{tar_file_name}"

    # Create a folder for the release
    base_path = "/users/nazlican.aka/"  # Change the path according to your path name
    release_dir = os.path.join(base_path,f"uniprot_release_{release_date}")
    os.makedirs(release_dir, exist_ok=True)

    tar_file_path = os.path.join(base_path,release_dir, tar_file_name)
    dat_file_name = "uniprot_sprot.dat.gz"
    renamed_dat_file_name = f"uniprot_sprot_{release_date}.dat.gz"
    renamed_dat_file_path = os.path.join(release_dir, renamed_dat_file_name)

    # Step 1: Download the tar.gz file
    try:
        print(f"Downloading {tar_file_name} from {download_url}...")
        urllib.request.urlretrieve(download_url, tar_file_path)
        print(f"Downloaded {tar_file_name} to {tar_file_path}.")
    except Exception as e:
        print(f"Failed to download {tar_file_name}. Error: {e}")
        return

    # Step 2: Extract the .dat.gz file from the tar.gz file
    try:
        print(f"Extracting {dat_file_name} from {tar_file_path}...")
        with tarfile.open(tar_file_path, "r:gz") as tar:
            # Extract only the uniprot_sprot.dat.gz file
            for member in tar.getmembers():
                if dat_file_name in member.name:
                    member.name = os.path.basename(member.name)  # Prevent directory traversal issues
                    tar.extract(member, release_dir)
                    os.rename(os.path.join(release_dir, dat_file_name), renamed_dat_file_path)
                    print(f"Extracted and renamed {dat_file_name} to {renamed_dat_file_name}.")
                    break
            else:
                print(f"{dat_file_name} not found in {tar_file_name}.")
    except Exception as e:
        print(f"Failed to extract {dat_file_name}. Error: {e}")

    # Step 3: Delete the tar.gz file
    try:
        os.remove(tar_file_path)
        print(f"Deleted {tar_file_name}.")
    except Exception as e:
        print(f"Failed to delete {tar_file_name}. Error: {e}")

if __name__ == "__main__":
    release_date = "2024_04" # change the wanted release number here for future releases
    download_and_extract_uniprot_release(release_date)
