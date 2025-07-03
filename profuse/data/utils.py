from pathlib import Path
import gzip
import shutil

def decompress_gz_file(gz_path):
    gz_path = Path(gz_path)
    output_path = gz_path.with_suffix('')  # remove .gz

    with gzip.open(gz_path, 'rb') as f_in:
        with open(output_path, 'wb') as f_out:
            shutil.copyfileobj(f_in, f_out)

    return output_path