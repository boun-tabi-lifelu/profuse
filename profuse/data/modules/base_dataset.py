import torch 
import logging
from typing import Dict, List
from torch.utils.data import Dataset
from profuse.data.dataset import ProteinRecord
from profuse.models.schema.inputs import BatchProteinInput
# ======================================
# Lightning-friendly DataModule (thin)
# ======================================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)

class TorchProteinDataset(Dataset):
    def __init__(self, records: List[ProteinRecord], **kwargs):
        """"
        Dataset for protein datasets.

        Args:
            protein_dataset: The protein dataset.
            split: The split of the dataset.
        """
        super().__init__()
        logger.info(f"Initializing {self.__class__.__name__} with {len(records)} records.")
        self.records = [
            record for record in records
        ]


    def __len__(self):
        return len(self.records)
    
    def __getitem__(self, idx):
        return self.records[idx]


class SequenceDataset(TorchProteinDataset):
    
    def __init__(self, records: List[ProteinRecord], device: str = "cpu", external_sequences: Dict[str, str] = None, **kwargs):
        super().__init__(records, **kwargs)
        self.device = device
        self.external_sequences = external_sequences
        from profuse.data.io.cafa5 import load_cafa_fasta
        external_sequences = load_cafa_fasta("/Users/curiousspeck/Workspace/profuse/data/benchmarks/cafa5/Train/train_sequences.fasta")
        self.fill_missing_sequences(external_sequences)
        external_sequences = load_cafa_fasta("/Users/curiousspeck/Workspace/profuse/data/benchmarks/cafa5/Test (Targets)/testsuperset.fasta")
        self.fill_missing_sequences(external_sequences)

    def fill_missing_sequences(self, external_sequences: Dict[str, str]):
        counter = 0 
        for record in self.records:
            if record.sequence is None and external_sequences is not None:
                if record.uid in external_sequences.records:
                    counter += 1
                    record.sequence = external_sequences.records[record.uid].sequence
                else:
                    raise ValueError(f"Missing sequence for protein ID {record.uid} and external sequence not exists in provided set.")
            elif record.sequence is None:
                raise ValueError(f"Missing sequence for protein ID {record.uid} and no external sequences provided.")
        logger.info("All missing sequences filled from external sources, total filled: %d", counter)

    def __getitem__(self, idx):
        record = self.records[idx]
        return {
            'protein_id': record.uid,
            'sequence': record.sequence,
            'labels': record.labels
        }

    def collate_fn(self, batch: List[Dict]) -> BatchProteinInput:
        # include labels if available
        labels = torch.tensor([item["labels"] for item in batch], dtype=torch.float32) if any(item["labels"] is not None for item in batch) else None
        return BatchProteinInput(
            protein_ids=[item['protein_id'] for item in batch],
            sequences=[item['sequence'] for item in batch],  # raw strings
            labels=labels
        )

