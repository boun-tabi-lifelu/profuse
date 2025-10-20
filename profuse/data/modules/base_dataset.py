import torch 
from typing import Dict, List
from torch.utils.data import Dataset
from profuse.data.dataset import ProteinRecord
from profuse.models.schema.inputs import BatchProteinInput
# ======================================
# Lightning-friendly DataModule (thin)
# ======================================

class TorchProteinDataset(Dataset):
    def __init__(self, records: List[ProteinRecord], **kwargs):
        """"
        Dataset for protein datasets.

        Args:
            protein_dataset: The protein dataset.
            split: The split of the dataset.
        """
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
        labels = torch.tensor([item["labels"] for item in batch], dtype=torch.float32) #, device=self.device)
        return BatchProteinInput(
            protein_ids=[item['protein_id'] for item in batch],
            sequences=[item['sequence'] for item in batch],  # raw strings
            labels=labels
        )
