from pathlib import Path
import gzip
import shutil
import tarfile
import os

def decompress_gz_file(gz_path):
    gz_path = Path(gz_path)
    output_path = gz_path.with_suffix('')  # remove .gz

    with gzip.open(gz_path, 'rb') as f_in:
        with open(output_path, 'wb') as f_out:
            shutil.copyfileobj(f_in, f_out)

    return output_path

def extract_and_decompress_tar_file(tar_path: Path) -> Path:
    """
    Extracts the .dat.gz file from a UniProt tar archive and decompresses it.

    Returns:
        Path to the decompressed .dat file.
    """
    with tarfile.open(tar_path, 'r') as tar:
        for member in tar.getmembers():
            filename = Path(member.name).name.lower()
            if filename.endswith('.dat.gz'):
                # Extract .dat.gz
                gz_path = tar_path.parent / filename
                tar.extract(member, path=tar_path.parent)

                # Decompress .gz to .dat
                dat_path = gz_path.with_suffix('')  # removes .gz
                with gzip.open(gz_path, 'rb') as f_in:
                    with open(dat_path, 'wb') as f_out:
                        shutil.copyfileobj(f_in, f_out)

                return dat_path

    raise FileNotFoundError("No .dat.gz file found in tar archive")


def get_data_root() -> Path:
    """Return the canonical data directory (env-var override)."""
    return Path(os.getenv("PROFUSE_DATA_DIR", "./data")).expanduser().resolve()