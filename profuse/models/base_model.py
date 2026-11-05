import abc
import dataclasses
import torch
import torch.nn as nn
import logging
import os
from pathlib import Path
from tqdm import tqdm
# set logging level to INFO
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

from typing import Union, List, Optional, Dict, Iterable, Tuple
from hydra.utils import instantiate
from omegaconf import OmegaConf, ListConfig, DictConfig

from .encoders.base import BaseProteinEncoder, MultiModalEncoder
from .prediction_heads.base import BasePredictionHead
from .pooling.base import BasePooling
from .encoders.base import BaseGOEncoder
from .fusion.base import BaseFusion
from .schema.inputs import BatchProteinInput, BatchGOInput
from .schema.outputs import BatchAnnotationOutput, BatchResidueEmbeddingOutput, BatchProteinEmbeddingOutput, BatchGOEmbeddingOutput
from .utils import load_torch_checkpoint

class BaseModel(nn.Module, abc.ABC):
    @staticmethod
    def _move_prediction_batch_to_device(batch, device: str):
        if isinstance(batch, BatchProteinInput):
            structures = batch.structures
            labels = batch.labels
            features = batch.features

            if hasattr(structures, "to"):
                batch_backup = getattr(structures, "batch", None)
                structures = structures.to(device)
                if getattr(structures, "batch", None) is None and batch_backup is not None:
                    structures.batch = batch_backup.to(device)

            if isinstance(labels, torch.Tensor):
                labels = labels.to(device)

            if isinstance(features, dict):
                features = {
                    key: (
                        value.to(device)
                        if isinstance(value, torch.Tensor)
                        else (value.to(device) if hasattr(value, "to") else value)
                    )
                    for key, value in features.items()
                }

            return dataclasses.replace(
                batch,
                structures=structures,
                labels=labels,
                features=features,
            )

        if hasattr(batch, "to"):
            return batch.to(device)

        return batch

    @staticmethod
    def _infer_function_head_input_dim(
        protein_encoder: Union[BaseProteinEncoder, MultiModalEncoder],
        fusion: Optional[Union[Dict[str, BaseFusion], nn.ModuleDict]],
        *,
        output_dim: Optional[int] = None,
    ) -> int:
        """Infer FunctionPredictionHead.input_dim from the active model stack.

        For standard protein-only classifiers, the head consumes the protein
        encoder output directly. For crossmodal protein-GO fusion models, the head
        consumes classwise scores after fusion, so its input width should match
        the class dimension.
        """
        if isinstance(fusion, (dict, nn.ModuleDict)):
            if "crossmodal" in fusion and output_dim not in (None, 0):
                return int(output_dim)

            for key in ("late", "default"):
                if key in fusion:
                    fusion_dim = getattr(fusion[key], "output_dim", None)
                    if fusion_dim not in (None, 0):
                        return int(fusion_dim)
        elif fusion is not None:
            fusion_dim = getattr(fusion, "output_dim", None)
            if fusion_dim not in (None, 0):
                return int(fusion_dim)

        encoder_dim = getattr(protein_encoder, "output_dim", None)
        if encoder_dim not in (None, 0):
            return int(encoder_dim)

        raise ValueError(
            "Cannot infer FunctionPredictionHead.input_dim automatically. "
            "Set heads.input_dim explicitly, or use an encoder/fusion that "
            "exposes output_dim."
        )

    @classmethod
    def _resolve_head_config(
        cls,
        head_cfg: Union[DictConfig, dict],
        protein_encoder: Union[BaseProteinEncoder, MultiModalEncoder],
        fusion: Optional[Union[Dict[str, BaseFusion], nn.ModuleDict]],
    ) -> Union[DictConfig, dict]:
        """Fill auto-resolved FunctionPredictionHead fields before instantiate()."""
        if not isinstance(head_cfg, (DictConfig, dict)):
            return head_cfg

        target = head_cfg.get("_target_", None)
        if target != "profuse.models.prediction_heads.classifier.FunctionPredictionHead":
            return head_cfg

        input_dim = head_cfg.get("input_dim", None)
        if input_dim not in (None, "", "auto"):
            return head_cfg

        output_dim = head_cfg.get("output_dim", None)
        resolved_input_dim = cls._infer_function_head_input_dim(
            protein_encoder,
            fusion,
            output_dim=output_dim,
        )

        if isinstance(head_cfg, DictConfig):
            resolved_cfg = OmegaConf.create(
                OmegaConf.to_container(head_cfg, resolve=False)
            )
            OmegaConf.update(
                resolved_cfg,
                "input_dim",
                int(resolved_input_dim),
                force_add=True,
            )
            return resolved_cfg

        resolved_cfg = dict(head_cfg)
        resolved_cfg["input_dim"] = int(resolved_input_dim)
        return resolved_cfg

    def __init__(
        self,
        protein_encoder: Union[BaseProteinEncoder, MultiModalEncoder],
        pooling: BasePooling,
        heads: Union[BasePredictionHead, List[BasePredictionHead]],
        go_encoder: Optional[Union[BaseGOEncoder, MultiModalEncoder]] = None,
        fusion: Optional[Union[Dict[str, BaseFusion], nn.ModuleDict]] = None,
        featuriser: Optional[nn.Module] = None,  # TODO: BaseFeaturizer class
        go_featuriser: Optional[nn.Module] = None,
        task_transform: Optional[nn.Module] = None,
        hierarchy_constraint: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.protein_encoder = protein_encoder
        self.pooling = pooling
        self.go_encoder = go_encoder
        self.featuriser = featuriser
        self.go_featuriser = go_featuriser
        self.task_transform = task_transform
        # Optional HierarchyMaxConstraint applied to the concatenated head logits in eval mode.
        self.hierarchy_constraint = hierarchy_constraint

        if isinstance(heads, (list, ListConfig)):
            self.heads = nn.ModuleList(heads)
        else:
            self.heads = nn.ModuleList([heads])

        if isinstance(fusion, dict):
            self.fusions = nn.ModuleDict(fusion)
        elif isinstance(fusion, nn.ModuleDict):
            self.fusions = fusion
        elif fusion is not None:
            self.fusions = nn.ModuleDict({"default": fusion})
        else:
            self.fusions = nn.ModuleDict()
            
        logger.info(
            f"Initialized BaseModel with encoder={protein_encoder.__class__.__name__}, "
            f"pooling={pooling.__class__.__name__}, "
            f"heads={[h.__class__.__name__ for h in (heads if isinstance(heads, list) else [heads])]}, "
            f"go_encoder={None if go_encoder is None else go_encoder.__class__.__name__}, "
            f"fusions={list(fusion.keys()) if isinstance(fusion, dict) else list(fusion) if fusion is not None else []}, "
            f"featuriser={None if featuriser is None else featuriser.__class__.__name__}, "
            f"go_featuriser={None if go_featuriser is None else go_featuriser.__class__.__name__}, "
            f"task_transform={None if task_transform is None else task_transform.__class__.__name__}, "
            f"hierarchy_constraint={None if hierarchy_constraint is None else hierarchy_constraint.__class__.__name__}"
        )
    
    def bind_dataset(self, dataset_manager) -> None:
        """Inject runtime dataset info into the model after instantiation.

        Called by ``train.py`` once the dataset is loaded and filtered.
        Override in subclasses for model-specific needs (call ``super()`` first).

        Parameters
        ----------
        dataset_manager : ProteinDatasetManager
            The manager that holds label maps, GO terms, etc.
        """
        # Common: inject label2id / id2label if the model has those attributes
        # go_terms_to_ids = {"GO:xxxx": 0, ...}  (term → int)
        # id2label needs to be the inverse: {0: "GO:xxxx", ...}  (int → term)
        if not hasattr(self, "label2id") or getattr(self, "label2id") is None:
            self.label2id = dataset_manager.go_terms_to_ids
        if not hasattr(self, "id2label") or getattr(self, "id2label") is None:
            self.id2label = {v: k for k, v in dataset_manager.go_terms_to_ids.items()}
        if getattr(self, "hierarchy_constraint", None) is not None:
            self.hierarchy_constraint.bind_dataset(dataset_manager, self.label2id)

    def encode_protein(
        self,
        protein_input: BatchProteinInput,
        *,
        level: str = "protein",  # "protein" or "residue"
        apply_fusion: bool = True,
    ) -> Union[BatchProteinEmbeddingOutput, BatchResidueEmbeddingOutput]:
        """
        Generic encoding API that works with any BaseProteinEncoder.

        Parameters
        ----------
        protein_input : BatchProteinInput
            Batched protein data as used in `forward`.
        level : {"protein", "residue"}
            - "protein": return BatchProteinEmbeddingOutput
              (residue-level encoders are pooled; protein-level encoders pass through).
            - "residue": return BatchResidueEmbeddingOutput
              (only valid if encoder actually returns residue-level embeddings).
        apply_fusion : bool
            If True, apply "early" and "late" fusions that are purely protein-side.
            Crossmodal/GO-specific fusions are intentionally NOT applied here.

        Returns
        -------
        Union[BatchProteinEmbeddingOutput, BatchResidueEmbeddingOutput]
        """

        # 1) Apply optional featuriser / task_transform, same as in forward
        if self.featuriser is not None:
            protein_input = self.featuriser(protein_input)
        if self.task_transform is not None:
            protein_input = self.task_transform(protein_input)

        # 2) Encode with arbitrary protein_encoder
        protein_repr = self.protein_encoder(protein_input)

        # 3) Early fusion (pure protein side)
        if apply_fusion and "early" in self.fusions:
            protein_repr = self.fusions["early"](protein_repr)

        # 4) Handle residue-level vs protein-level encoder outputs
        if isinstance(protein_repr, BatchResidueEmbeddingOutput):
            if level == "residue":
                # Optionally apply late fusion at residue-level (if defined that way)
                if apply_fusion and "late" in self.fusions:
                    protein_repr = self.fusions["late"](protein_repr)
                return protein_repr

            elif level == "protein":
                if self.pooling is None:
                    raise ValueError(
                        "encode_protein(level='protein') called on residue-level encoder "
                        "but BaseModel.pooling is None."
                    )
                # Pool residues -> protein-level
                protein_repr = self.pooling(protein_repr)

                if apply_fusion and "late" in self.fusions:
                    protein_repr = self.fusions["late"](protein_repr)

                if not isinstance(protein_repr, BatchProteinEmbeddingOutput):
                    raise TypeError(
                        f"Pooling must return BatchProteinEmbeddingOutput, got {type(protein_repr)}"
                    )
                return protein_repr

            else:
                raise ValueError(f"Unknown level '{level}', expected 'protein' or 'residue'.")

        elif isinstance(protein_repr, BatchProteinEmbeddingOutput):
            # Encoder already gives protein-level embeddings
            if level == "residue":
                raise ValueError(
                    "encode_protein(level='residue') requested, but protein_encoder "
                    "returns BatchProteinEmbeddingOutput (no residue-level available)."
                )

            # level == "protein"
            # Optionally let pooling operate at protein-level (e.g., if it's identity or some block)
            if self.pooling is not None:
                protein_repr = self.pooling(protein_repr)

            if apply_fusion and "late" in self.fusions:
                protein_repr = self.fusions["late"](protein_repr)

            return protein_repr

        else:
            raise TypeError(
                f"protein_encoder must return BatchResidueEmbeddingOutput or "
                f"BatchProteinEmbeddingOutput, got {type(protein_repr)}"
            )

    def encode_go(
        self,
        go_input: BatchGOInput,
    ) -> BatchGOEmbeddingOutput:
        """
        Generic GO encoding API that works with any BaseGOEncoder.

        Parameters
        ----------
        go_input : BatchGOInput
            Batched GO data as used in `forward`.

        Returns
        -------
        BatchGOEmbeddingOutput
        """

        if self.go_encoder is None:
            raise ValueError("BaseModel.encode_go() called but go_encoder is None.")

        if self.go_featuriser is not None:
            go_input = self.go_featuriser(go_input)
        go_repr = self.go_encoder(go_input)
        return go_repr

    def forward(self, protein_input: BatchProteinInput, go_input: BatchGOInput = None) -> BatchAnnotationOutput:
        """Forward pass."""
        if self.featuriser is not None:
            protein_input = self.featuriser(protein_input)  
        if self.task_transform is not None:
            protein_input = self.task_transform(protein_input)
        protein_repr = self.protein_encoder(protein_input)

        if "early" in self.fusions:
            protein_repr = self.fusions["early"](protein_repr)

        residue_fusion_keys = [
            name
            for name, fusion in self.fusions.items()
            if getattr(fusion, "consumes_residue_embeddings", False)
        ]

        if isinstance(protein_repr, BatchResidueEmbeddingOutput):
            if residue_fusion_keys:
                pass
            elif self.pooling is None:
                raise ValueError(
                    "protein_encoder returned residue-level embeddings but pooling is None. "
                    "Set a pooling strategy in the model config, or configure a fusion "
                    "module that consumes residue embeddings."
                )
            else:
                protein_repr = self.pooling(protein_repr)
        elif isinstance(protein_repr, BatchProteinEmbeddingOutput):
            if self.pooling is not None:
                protein_repr = self.pooling(protein_repr)
        else:
            raise ValueError(
                f"protein_encoder must return BatchResidueEmbeddingOutput or "
                f"BatchProteinEmbeddingOutput, got {type(protein_repr)}"
            )

        # If crossmodal fusion is configured but no GO batch is provided,
        # auto-construct a shared candidate GO set from available vocab.
        if go_input is None and "crossmodal" in self.fusions:
            if self.go_encoder is None:
                raise ValueError(
                    "Fusion 'crossmodal' is configured, but go_encoder is None."
                )

            candidate_terms = None
            if self.go_featuriser is not None and hasattr(self.go_featuriser, "term2id"):
                term2id = getattr(self.go_featuriser, "term2id", None)
                if isinstance(term2id, dict) and term2id:
                    candidate_terms = list(term2id.keys())

            if candidate_terms is None and hasattr(self, "label2id"):
                label2id = getattr(self, "label2id", None)
                if isinstance(label2id, dict) and label2id:
                    candidate_terms = list(label2id.keys())

            if candidate_terms is None:
                raise ValueError(
                    "Fusion 'crossmodal' requires GO terms. Provide go_input explicitly "
                    "or set go_featuriser.term2id / model.label2id (e.g. via bind_dataset)."
                )

            if protein_input.protein_ids is not None:
                batch_size = len(protein_input.protein_ids)
            elif protein_input.sequences is not None:
                batch_size = len(protein_input.sequences)
            elif isinstance(protein_input.labels, torch.Tensor):
                batch_size = int(protein_input.labels.shape[0])
            else:
                raise ValueError(
                    "Cannot infer batch size to auto-construct GO input for crossmodal fusion."
                )

            go_input = BatchGOInput(go_terms=[candidate_terms] * batch_size)

        go_repr = None
        if go_input is not None:
            if self.go_encoder is None:
                raise ValueError("go_encoder is required when go_input is provided")
            if self.go_featuriser is not None:
                go_input = self.go_featuriser(go_input)
            go_repr = self.go_encoder(go_input)
        if "crossmodal" in self.fusions:
            protein_repr = self.fusions["crossmodal"](protein_repr, go_repr)
    
        if "late" in self.fusions:
            protein_repr = self.fusions["late"](protein_repr)
    

        annotations = []
        for head in self.heads:
            annotations.append(head(protein_repr, go_repr))

        logits = torch.cat([annotation.logits for annotation in annotations], dim=1)
        if self.hierarchy_constraint is not None and not self.training:
            # Training passes raw logits to the objective (MCLoss needs them).
            logits = self.hierarchy_constraint(logits)

        return BatchAnnotationOutput(
            logits=logits,
            protein_ids=protein_input.protein_ids,
        )
    
    def predict(self, protein_input: BatchProteinInput, go_input: BatchGOInput = None) -> BatchAnnotationOutput:
        """Predict annotations for a protein."""
        return self(protein_input, go_input)

    def predict_loader(
        self,
        loader: Iterable,
        *,
        device: str = "cpu",
        threshold: float = 0.0,
        id_to_go: Optional[Dict[int, str]] = None,
        apply_sigmoid: bool = True,
    ) -> List[Tuple[str, str, float]]:
        """
        Run inference over a DataLoader / iterable of batches and return
        (protein_id, label_or_go_term, score) rows.

        Parameters
        ----------
        loader : Iterable
            Iterable yielding batches compatible with `self.predict`.
        device : str
            Device to move batches to if they have a `.to()` method.
        threshold : float
            Keep only scores >= threshold.
        id_to_go : Optional[Dict[int, str]]
            Optional mapping from label index -> GO term. If None, use "label_{j}".
        apply_sigmoid : bool
            If True, apply sigmoid to logits before thresholding.
        """
        self.eval()
        all_rows: List[Tuple[str, str, float]] = []

        with torch.no_grad():
            for batch in tqdm(loader):
                batch = self._move_prediction_batch_to_device(batch, device)

                out = self.predict(batch)  # BatchAnnotationOutput
                logits = out.logits  # (B, num_labels)

                if apply_sigmoid:
                    scores = torch.sigmoid(logits)
                else:
                    scores = logits

                scores = scores.cpu()
                protein_ids = list(out.protein_ids)

                for i, pid in enumerate(protein_ids):
                    row_scores = scores[i]
                    for j, score in enumerate(row_scores):
                        s = float(score)
                        if s < threshold:
                            continue
                        if id_to_go is not None:
                            label = id_to_go.get(int(j), f"label_{j}")
                        else:
                            label = f"label_{j}"
                        all_rows.append((pid, label, s))

        return all_rows



    @classmethod
    def create(cls, model=None, *, config=None, init_kwargs: Optional[Dict[str, object]] = None):
        """Unified model creation entrypoint for config, registry, or class references."""
        from .factory import instantiate_model

        return instantiate_model(
            model=model,
            config=config,
            init_kwargs=init_kwargs,
            base_model_cls=cls,
        )

    @classmethod
    def from_config(cls, config):
        """Hydra-style instantiation from config."""
        return cls.create(config=config)

    def get_config(self):
        encoder_config = (
            self.protein_encoder.get_config()
            if hasattr(self.protein_encoder, 'get_config')
            else {}
        )
        return {
            "protein_encoder": self.protein_encoder.__class__.__name__,
            "protein_encoder_config": encoder_config,
            "pooling": self.pooling.__class__.__name__,
            "heads": [h.__class__.__name__ for h in self.heads],
            "go_encoder": self.go_encoder.__class__.__name__ if self.go_encoder else None,
            "fusions": list(self.fusions.keys()),
            "featuriser": self.featuriser.cfg if self.featuriser and hasattr(self.featuriser, 'cfg') else None,
            "go_featuriser": self.go_featuriser.cfg if self.go_featuriser and hasattr(self.go_featuriser, 'cfg') else None,
            "task_transform": self.task_transform.__class__.__name__ if self.task_transform else None,
            "hierarchy_constraint": (
                self.hierarchy_constraint.__class__.__name__
                if getattr(self, "hierarchy_constraint", None) is not None
                else None
            ),
        }
    
    def save(self, config, save_dir: str, filename: str = "model.pt"):
        """
        Save model weights and config.
        """
        os.makedirs(save_dir, exist_ok=True)
        model_path = os.path.join(save_dir, filename)
        config_path = os.path.join(save_dir, "config.yaml")

        torch.save(self.state_dict(), model_path)
        OmegaConf.save(config, config_path)

        logger.info(f"Saved model to {model_path}")
        logger.info(f"Saved config to {config_path}")

    @staticmethod
    def resolve_config_path(load_dir: str, filename: str = "model.pt") -> Path:
        """
        Resolve the most likely config.yaml location for a locally trained model.

        Supported layouts:
          - <load_dir>/config.yaml
          - <load_dir>/.hydra/config.yaml
          - <checkpoint_parent>/config.yaml when filename points into a subdir
          - <load_dir>/checkpoints/config.yaml for Lightning checkpoint runs
        """
        load_dir_path = Path(load_dir)
        model_path = load_dir_path / filename
        checkpoint_parent = model_path.parent

        candidates = [
            checkpoint_parent / "config.yaml",
            load_dir_path / "config.yaml",
            load_dir_path / "checkpoints" / "config.yaml",
            load_dir_path / ".hydra" / "config.yaml",
        ]

        seen = set()
        for candidate in candidates:
            candidate = candidate.resolve()
            if candidate in seen:
                continue
            seen.add(candidate)
            if candidate.is_file():
                return candidate

        searched = ", ".join(str(path) for path in candidates)
        raise FileNotFoundError(
            f"Config file not found for load_dir={load_dir!r}, filename={filename!r}. "
            f"Searched: {searched}"
        )

    @staticmethod
    def discover_model_filename(load_dir: str | Path) -> str:
        """Find the most likely model weights/checkpoint file in a local model directory."""
        load_dir_path = Path(load_dir)
        for filename in ("best_model.ckpt", "model.pt", "pytorch_model.bin"):
            if (load_dir_path / filename).is_file():
                return filename

        ckpt_files = sorted(load_dir_path.glob("*.ckpt"))
        if len(ckpt_files) == 1:
            return ckpt_files[0].name
        if len(ckpt_files) > 1:
            names = ", ".join(path.name for path in ckpt_files)
            raise ValueError(
                "Multiple checkpoint files found. Pass filename explicitly. "
                f"Candidates: {names}"
            )

        raise FileNotFoundError(
            "No model checkpoint found. Expected best_model.ckpt, model.pt, "
            "pytorch_model.bin, or a single *.ckpt file."
        )

    @classmethod
    def load_from_dir(cls, load_dir: str, 
                      filename: str = "model.pt", 
                      map_location: str = "cpu", strict: bool = True,  
                      config_override: Optional[DictConfig] = None,
                      ) -> "BaseModel":
        """
        Load model from directory containing model.pt and config.yaml, with optional config overrides.
         - config_override: a DictConfig or dict merged into the loaded model config.

        Expected layout:
          load_dir/
            config.yaml   # Hydra run config OR bare model config
            epoch=..step=..ckpt  # Lightning checkpoint with 'state_dict'
        """
        config_path = cls.resolve_config_path(load_dir, filename)
        model_path = os.path.join(load_dir, filename)

        assert os.path.exists(model_path), f"Model file not found: {model_path}"

  
        config = OmegaConf.load(config_path)
        if isinstance(config, DictConfig) and "model" in config:
            model_cfg = config.model
        else:
            model_cfg = config  

       # Generic overrides (e.g. change feature_key, change pooling, etc.)
        if config_override is not None:
            # allow plain dict or DictConfig
            if not isinstance(config_override, DictConfig):
                config_override = OmegaConf.create(config_override)
            model_cfg = OmegaConf.merge(model_cfg, config_override)
            
        model = cls.create(config=model_cfg)
        # model = cls.from_config(config)
        model.id2label = model_cfg.get("id2label", None)
        model.label2id = model_cfg.get("label2id", None)

        ckpt = load_torch_checkpoint(model_path, map_location=map_location)

        # Lightning-style checkpoint → weights are under "state_dict"
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        else:
            # plain torch.save(model.state_dict()) case
            state_dict = ckpt

        # Fix wrapper prefixes:
        #    - DDP may store every key under "module."
        #    - LightningModule stores the actual model under "model." alongside
        #      objective/metric state; keep only the model subtree in that case.
        def strip_matching_prefix(d, prefix, *, keep_unmatched=True):
            if not any(k.startswith(prefix) for k in d.keys()):
                return d

            stripped = {}
            dropped = []
            for key, value in d.items():
                if key.startswith(prefix):
                    stripped[key[len(prefix):]] = value
                elif keep_unmatched:
                    stripped[key] = value
                else:
                    dropped.append(key)

            if dropped:
                logger.debug(
                    "Dropped %d non-model checkpoint keys while extracting prefix '%s': %s",
                    len(dropped),
                    prefix,
                    dropped[:10],
                )
            return stripped

        state_dict = strip_matching_prefix(state_dict, "module.")
        state_dict = strip_matching_prefix(state_dict, "model.", keep_unmatched=False)

        # Load weights (set strict=False if you expect minor key mismatches)
        missing, unexpected = model.load_state_dict(state_dict, strict=strict)
        if missing or unexpected:
            logger.warning(
                f"While loading {model_path}, missing keys: {missing}, unexpected keys: {unexpected}"
            )

        # Log the effective feature_key so users see what the model expects
        if hasattr(model, 'protein_encoder') and hasattr(model.protein_encoder, 'feature_key'):
            logger.info(
                "Loaded model expects protein_encoder.feature_key='%s'",
                model.protein_encoder.feature_key,
            )

        logger.info(f"Loaded model from {model_path}")
        return model

    def __repr__(self):
        return f"{self.__class__.__name__}(config={self.get_config()})"



if __name__ == "__main__":
    from profuse.models.encoders.sequence.esm import ESMProteinEncoder
    from profuse.models.encoders.structure.gnn import GNNModel
    from profuse.models.pooling.base import MeanPooling
    from profuse.models.prediction_heads.classifier import FunctionPredictionHead
    
    
    protein_encoder = ESMProteinEncoder(path="~/.cache/profuse/esm", model="ESM-2-8M")
    pooling = MeanPooling()
    head = FunctionPredictionHead(input_dim=320, output_dim=10, hidden_dims=[100, 100])
    
    model = BaseModel(protein_encoder, pooling, [head], go_encoder=None, fusion=None, featuriser=None, task_transform=None)
    print(model)

   
    output = model(BatchProteinInput(sequences=["MALWMRLLPLLALLALWGPDPAAA", "MALWMRLLPLLALLALWGPDPAAA"]), )
    print(output)
    # run python -m profuse.models.base_model
    
    from profuse.models.encoders.structure.gnn import GNNLayerType, ActivationType
    structure_encoder = GNNModel(
        model_name= "GCN",
        layer_types= "GCN",
        n_hid= [128, 128],
        activations= ["relu"] * 2,
        dropout= 0.1,
        edge_types= 1,
        use_edge_weight= False,
        use_edge_features= False,   # use edge_attr
        heads= None,       # for GAT/GATv2/TransformerConv
        return_concat= True,        # also return concat per protein
    )
    from profuse.features.featurizer import ProteinFeaturizerConfig, StructureConfig, SequenceConfig, ProteinFeaturizer
    featurizer_cfg = ProteinFeaturizerConfig(
        mode="structure",
        str_cfg= StructureConfig(
            representation= "ca",
            scalar_node_features= ["amino_acid_one_hot", "alpha", "kappa"],
            vector_node_features= ["orientation"],
            edge_types= ["seq_forward", "seq_backward", "knn_16"],
            scalar_edge_features= ["edge_distance","edge_type","sequence_distance","pos_emb"],
            vector_edge_features= ["edge_vectors"],
            nan_to_num= True,
        )
    )
    featurizer = ProteinFeaturizer(featurizer_cfg)
    head = FunctionPredictionHead(input_dim=256, output_dim=489, hidden_dims=[100, 100])
    structure_model = BaseModel(structure_encoder, pooling, [head], go_encoder=None, fusion=None, featuriser=featurizer, task_transform=None)
    print(structure_model)

    from torch.utils.data import DataLoader
    from profuse.data.dataset_manager import ProteinDatasetManager
    from profuse.data.modules.structure_dataset import StructureDataset
    mgr = ProteinDatasetManager(
            source="data/benchmarks/PDBch",
            format="pdbch",
            aspect="MFO",
            dataset_name="pdbch",
            download_if_missing=True,
            transform_labels=True,
            num_classes=489,
            report_stats=True,
        )
    

    ds = StructureDataset(
        records=list(mgr.get_split_records("train")),
        device="cpu",
        raw_dir="data/benchmarks/PDBch/cif",
        processed_dir="data/benchmarks/PDBch/graphs",
        build_if_missing=True,
    )
    loader = DataLoader(ds, batch_size=4, shuffle=False, collate_fn=ds.collate_fn)
    batch = next(iter(loader))

    output = structure_model(batch)
    print(output)