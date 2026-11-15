from pathlib import Path
import requests
from tqdm import tqdm
import logging
from profuse.data.downloaders import BaseDownloader
from profuse.data.io.pdbch import _extract_pdb_zips
from profuse.data.benchmarks.registry import BenchmarkSpec, benchmark_registry
from profuse.data.utils import extract_zip
logger = logging.getLogger(__name__)


class BenchmarkDownloader(BaseDownloader):
    """
    Unified downloader for benchmark datasets (CAFA5, BlastKNN, etc.).
    Handles ZIP file downloads, extraction, and validation for various benchmark datasets.
    """
    
    def __init__(self, output_dir: Path):
        super().__init__(output_dir)
    
    
    def download(self, dataset_name: str) -> Path:
        """
        Download and extract a benchmark dataset.
        
        Args:
            dataset_name: Name of the dataset ('cafa5', 'blast_knn', etc.)
            
        Returns:
            Path to the extracted dataset directory
        """
        if dataset_name not in benchmark_registry.names():
            available = list(benchmark_registry.names())
            raise ValueError(f"Unknown dataset: {dataset_name}. Available: {available}")
        
        config = benchmark_registry.get(dataset_name)
        logger.info(f"Starting {config.description} download to {self.output_dir}")
        
        # Download and extract
        extracted_dir = self._download_and_extract(dataset_name, config)
        self._fetch_companion_files(dataset_name)

        logger.info(f"Successfully downloaded {dataset_name}: {extracted_dir}")
        return extracted_dir

    def _fetch_companion_files(self, dataset_name: str) -> None:
        """Fetch files published outside the benchmark zip (idempotent, checksum-verified)."""
        if dataset_name == "cafa6":
            from profuse.data.benchmarks.cafa6_eval import download_cafa6_evaluation, write_cafa6_test_terms

            # Zips are flattened into output_dir, so the CAFA6 root is output_dir itself.
            # Like CAFA3/CAFA5, the ground truth ends up in Test/test_terms.tsv.
            download_cafa6_evaluation(self.output_dir)
            write_cafa6_test_terms(self.output_dir)
    
    def _download_and_extract(self, dataset_name: str, config: BenchmarkSpec) -> Path:
        """Download and extract dataset."""
        zip_path = self.output_dir / f"{dataset_name}.zip"
        extracted_dir = self.output_dir / config.extracted_dir
        url = config.url
        expected_size = config.expected_size
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Check if already extracted
        if extracted_dir.exists() and any(extracted_dir.iterdir()):
            logger.info(f"{dataset_name} dataset already exists and extracted: {extracted_dir}")
            return extracted_dir
        
        # Check if zip file already exists and validate completeness
        if zip_path.exists():
            logger.info(f"{dataset_name} zip file already exists: {zip_path}")
            
            actual_size = zip_path.stat().st_size
            if actual_size < expected_size:
                logger.info("File is incomplete, deleting and downloading again")
                zip_path.unlink()
                return self._download_and_extract(dataset_name, config)  # Retry
            
            logger.info("File already exists and is complete.")
            
            # Extract if not already extracted
            if not extracted_dir.exists() or not any(extracted_dir.iterdir()):
                logger.info(f"Extracting existing {dataset_name} zip file...")
                extract_zip(zip_path, extracted_dir.parent)
            return extracted_dir
        
        # Download the file
        logger.info(f"Downloading {dataset_name} from {url}")
        self._download_file(url, zip_path, f"Downloading {dataset_name}")
        
        # Extract the zip file
        extracted_path = extract_zip(zip_path, extracted_dir.parent)
        logger.info(f"Downloaded and extracted {dataset_name} to {extracted_path}")
        
        # Post-process for PDBCH: extract PDB chain files from ZIPs
        self._post_process_extraction(dataset_name, extracted_path)

        return extracted_path
    
    def _post_process_extraction(self, dataset_name: str, extracted_dir: Path) -> None:
        """Run dataset-specific post-processing after extraction."""
        if dataset_name == "pdbch":
            logger.info(f"Post-processing PDBCH: extracting PDB chain files from ZIPs in {extracted_dir}...")
            try:
                _extract_pdb_zips(extracted_dir)
                logger.info("PDBCH PDB chain extraction completed successfully")
            except Exception as e:
                logger.warning(f"PDBCH PDB extraction warning: {e}")
    
    def _download_file(self, url: str, output_path: Path, description: str) -> None:
        """Download a file with progress bar."""
        try:
            response = requests.get(url, stream=True, timeout=30)
            response.raise_for_status()
            
            total_size = int(response.headers.get('Content-Length', 0))
            block_size = 1024 * 256  # 256KB chunks
            
            with open(output_path, 'wb') as f, tqdm(
                total=total_size, 
                unit='B', 
                unit_scale=True, 
                desc=description, 
                ncols=80
            ) as bar:
                for chunk in response.iter_content(chunk_size=block_size):
                    if chunk:  # Filter out keep-alive chunks
                        f.write(chunk)
                        bar.update(len(chunk))
                        
        except requests.RequestException as e:
            logger.error(f"Failed to download from {url}: {e}")
            if output_path.exists():
                output_path.unlink()  # Clean up partial download
            raise Exception(f"Failed to download from {url}: {e}")
  


if __name__ == "__main__":
    downloader = BenchmarkDownloader(Path("/cta/users/guludogan/profuse/data/benchmarks"))
    downloader.download("cafa5")
