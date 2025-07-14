
import hydra
import logging
from omegaconf import DictConfig
from profuse.models.base_model import BaseModel
from profuse.models.lightning_module import BaseLightningModule
from profuse.data.dataloader import ProteinDataLoader
from pytorch_lightning import Trainer
from profuse.models.schema.inputs import BatchProteinInput 
from profuse.models.schema.outputs import BatchAnnotationOutput
import pandas as pd
import json
from typing import Dict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def save_results(outputs: BatchAnnotationOutput, cfg: DictConfig, go_terms_to_ids: Dict[str, int], format: str = "csv", confidence_threshold: float = None):
    """"
    Save the results to a file.
    Args:
        outputs: BatchAnnotationOutput
        cfg: DictConfig
        go_terms_to_ids: Dict[str, int]
        format: str
        confidence_threshold: float
    """
    outputs.logits = outputs.logits.cpu().numpy()
    if confidence_threshold is not None:
        outputs.logits = outputs.logits > confidence_threshold

    # check shape of outputs.logits
    if outputs.logits.shape[-1] != len(go_terms_to_ids):
        raise ValueError(f"Number of logits {outputs.logits.shape[1]} does not match number of GO terms {len(go_terms_to_ids)}")

    
    # [protein_id, GO-term, logit]
    # [protein_id, GO-term, logit]
    # ...
    # [protein_id, GO-term, logit]
    # [protein_id, GO-term, logit]

    output_list = []
    for i in range(outputs.logits.shape[0]):
        for j in range(outputs.logits.shape[1]):
            output_list.append([outputs.protein_ids[i], go_terms_to_ids[j], outputs.logits[i, j]])
    
    sep = "\t" if format == "tsv" else ","
    pd.DataFrame(output_list, columns=["protein_id", "go_term", "logit"]).to_csv(cfg.output.path, index=False, sep=sep)
  

def predict_dataset(cfg):
    """
    Predict the dataset.
    """
    lightning_module = BaseLightningModule.load_from_dir(cfg.model.path)
    logger.info("Lightning module initialized", lightning_module)
    logger.info("Loading dataset", cfg.dataset)
    loader = ProteinDataLoader(**cfg.dataset)
    if loader.device is None:
        loader.device = cfg.trainer.accelerator
    trainer = Trainer(**cfg.trainer)
    logger.info("Starting training")
    trainer.predict(lightning_module, loader)

def predict_protein(input, cfg):
    """
    Predict the protein.
    """
    model = BaseModel.load_from_dir(cfg.model.path)
    logger.info("Model initialized", model)
    logger.info("Starting inference")
    outputs = model.predict(input)
    save_results(outputs, cfg)

@hydra.main(config_path="conf", config_name="inference", version_base="1.1")
def main(cfg: DictConfig):
    logger.info("Hydra config:\n", cfg)
    if cfg.go_terms is not None:
        with open(cfg.go_terms, "r") as f:
            go_terms = json.load(f)
    logger.info("GO terms loaded", go_terms)

    if cfg.dataset is not None:
        predict_dataset(cfg)
    elif cfg.sequence is not None:
        protein_input = BatchProteinInput(sequences=cfg.sequence)
        predict_protein(protein_input, cfg)
    elif cfg.structure is not None:
        protein_input = BatchProteinInput(structure=cfg.structure)
        predict_protein(protein_input, cfg)
        raise NotImplementedError("Structure inference not implemented")
    else:
        raise ValueError("No dataset, sequence, or structure provided")

if __name__ == "__main__":
    main()