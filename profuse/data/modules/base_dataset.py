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
    
    def __init__(self, records: List[ProteinRecord], device: str = "cpu", **kwargs):
        super().__init__(records, **kwargs)
        self.device = device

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
