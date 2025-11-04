# protein_embeddings_all.py

import os
import json
from typing import Dict, List, Any, Iterable, Tuple, Optional

import datasets
import torch


_CITATION = ""  # fill in
_DESCRIPTION = """
Protein-level (or residue-level) embedding dataset for Profuse.

Each example corresponds to one protein and contains:
- protein_id: string identifier
- embedding: float vector (e.g., from any encoder: ESM, GNN, fused model, etc.)
- model: name of the model used to generate embeddings
- level: 'protein' or 'residue'

The dataset covers ALL proteins for which embeddings were generated; users can
filter locally by protein_id or other metadata.
"""

_HOMEPAGE = ""
_LICENSE = "CC-BY-4.0"  # or whatever you choose


class ProteinEmbeddingsConfig(datasets.BuilderConfig):
    """
    Config for a particular embedding model (all proteins, no GO aspect split).

    There are two ways to specify shards:

    1) Explicit list of shard files (shard_files).
    2) A manifest JSON file (manifest_file) that lists the shard files and
       other metadata (recommended).

    Args:
        shard_files: list of relative paths to .pt shards in the repo.
        manifest_file: path to a JSON manifest describing shards & metadata.
            Example manifest format:
            {
                "model_name": "my_encoder_v1",
                "embedding_dim": 512,
                "level": "protein",
                "shards": [
                    "embeddings/my_encoder_v1_shard_000.pt",
                    "embeddings/my_encoder_v1_shard_001.pt"
                ]
            }

        embedding_dim: dimensionality of the embedding vectors (if <=0, try to
                       infer from manifest).
        model_name: name/identifier of the encoder model.
        level: "protein" or "residue" (for now we mostly expect "protein").
    """

    def __init__(
        self,
        *,
        shard_files: Optional[List[str]] = None,
        manifest_file: Optional[str] = None,
        embedding_dim: int = -1,
        model_name: str = "unknown",
        level: str = "protein",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.shard_files = shard_files or []
        self.manifest_file = manifest_file
        self.embedding_dim = embedding_dim
        self.model_name = model_name
        self.level = level


class ProteinEmbeddings(datasets.GeneratorBasedBuilder):
    """Protein embedding dataset for Profuse (all proteins)."""

    BUILDER_CONFIG_CLASS = ProteinEmbeddingsConfig

    # One generic config; actual metadata comes from the manifest.
    BUILDER_CONFIGS = [
        ProteinEmbeddingsConfig(
            name="default",
            version=datasets.Version("1.0.0"),
            description="Protein embeddings for all proteins (generic).",
            manifest_file=os.path.join("embeddings", "manifest.json"),
            embedding_dim=-1,          # will be inferred from manifest if present
            model_name="unknown",      # can be overridden by manifest
            level="protein",           # can be overridden by manifest
        ),
    ]

    DEFAULT_CONFIG_NAME = "default"

    # --- Internal cache for manifest metadata (not required, but nice) ---
    _manifest_meta: Optional[Dict[str, Any]] = None

    # --------------------------------------------------------------------- #
    # Helpers
    # --------------------------------------------------------------------- #

    def _local_manifest_path(self) -> Optional[str]:
        """
        Resolve the manifest path relative to this script.

        On the Hub, dataset repos are cloned locally, so we can open files
        relative to this script directory.
        """
        if self.config.manifest_file is None:
            return None
        script_dir = os.path.dirname(__file__)
        return os.path.join(script_dir, self.config.manifest_file)

    def _load_manifest_local(self) -> Optional[Dict[str, Any]]:
        """
        Load manifest JSON from local file system (without using dl_manager).
        Used in _info to infer embedding_dim/model_name/level.
        """
        path = self._local_manifest_path()
        if path is None or not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _resolve_shards_from_manifest(
        self, dl_manager: datasets.DownloadManager
    ) -> List[str]:
        """Read manifest JSON (via dl_manager) and return list of shard paths."""
        manifest_rel = self.config.manifest_file
        if manifest_rel is None:
            raise ValueError(
                "manifest_file is None, but _resolve_shards_from_manifest was called."
            )

        # Download the manifest file itself (Hub / remote compatible)
        manifest_path = dl_manager.download(manifest_rel)

        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        # Keep the manifest metadata around if we want
        self._manifest_meta = manifest

        # Expect manifest["shards"] to be a list of relative paths
        shards = manifest.get("shards", [])
        if not shards:
            raise ValueError(
                f"Manifest {manifest_rel} did not contain any 'shards'. "
                "Expected a key 'shards' with a list of .pt file paths."
            )

        # Download all shard files listed in the manifest
        shard_paths = dl_manager.download(shards)
        return shard_paths

    # --------------------------------------------------------------------- #
    # Required HF Dataset methods
    # --------------------------------------------------------------------- #

    def _info(self) -> datasets.DatasetInfo:
        """
        Define dataset schema.

        We try to determine embedding_dim, model_name, and level using:
        1) Config values, if provided.
        2) Otherwise: manifest JSON (if present).
        """
        dim = self.config.embedding_dim
        model_name = self.config.model_name
        level = self.config.level

        # If embedding_dim/model_name/level are not set, try to read from manifest
        manifest = self._load_manifest_local()
        if manifest is not None:
            if dim <= 0:
                dim = int(manifest.get("embedding_dim", dim))
            if model_name == "unknown":
                model_name = manifest.get("model_name", model_name) or model_name
            if level == "protein":
                # override only if manifest explicitly has level
                level = manifest.get("level", level) or level

        if dim <= 0:
            raise ValueError(
                "Embedding dimension is not set. Please provide 'embedding_dim' "
                "in the config or in the manifest JSON."
            )

        # Save resolved values back into config, so _generate_examples can reuse them
        self.config.embedding_dim = dim
        self.config.model_name = model_name
        self.config.level = level

        features = datasets.Features(
            {
                "protein_id": datasets.Value("string"),
                # Fixed-size float vector of dimension d
                "embedding": datasets.Array2D(shape=(dim,), dtype="float32"),
                "model": datasets.Value("string"),
                "level": datasets.Value("string"),
                # optional metadata fields you might add later:
                # "split": datasets.Value("string"),
                # "length": datasets.Value("int32"),
                # "tax_id": datasets.Value("int32"),
            }
        )

        return datasets.DatasetInfo(
            description=_DESCRIPTION,
            features=features,
            homepage=_HOMEPAGE,
            license=_LICENSE,
            citation=_CITATION,
        )

    def _split_generators(self, dl_manager: datasets.DownloadManager):
        """
        Single split containing ALL proteins.

        We either:
          - read shard file paths from a manifest JSON, or
          - use the explicit shard_files list from the config.

        dl_manager.download resolves the shard URLs and works with
        streaming / non-streaming usage.
        """
        if self.config.manifest_file is not None:
            shard_paths = self._resolve_shards_from_manifest(dl_manager)
        else:
            if not self.config.shard_files:
                raise ValueError(
                    "Neither manifest_file nor shard_files were provided in the config. "
                    "Please specify at least one."
                )
            shard_paths = dl_manager.download(self.config.shard_files)

        return [
            datasets.SplitGenerator(
                name=datasets.Split.TRAIN,
                gen_kwargs={"files": shard_paths},
            )
        ]

    def _generate_examples(self, files: List[str]) -> Iterable[Tuple[int, Dict[str, Any]]]:
        """
        Yield examples from the shard files.

        Expected shard format (torch.save):

        {
            "protein_ids": List[str],                # length N
            "embeddings": torch.FloatTensor[N, d],   # OR list of (d,) tensors
            "model_name": str,                       # optional (overrides config.model_name if present)
            "level": "protein" or "residue",         # optional
            # Optional extra metadata (ignored here unless you add matching features):
            # "split": List[str],
            # "lengths": List[int],
            # "tax_ids": List[int],
        }

        This function is compatible with streaming: HF will only read the next shard
        as needed.
        """
        example_id = 0
        expected_dim = self.config.embedding_dim

        for path in files:
            data = torch.load(path, map_location="cpu")

            protein_ids = data["protein_ids"]
            embeddings = data["embeddings"]

            shard_model_name = data.get("model_name", self.config.model_name)
            shard_level = data.get("level", self.config.level)

            # Optional lists:
            # splits = data.get("split")
            # lengths = data.get("lengths")
            # tax_ids = data.get("tax_ids")

            # Normalize embeddings into a list of 1D tensors
            if isinstance(embeddings, torch.Tensor):
                # embeddings: (N, d)
                if embeddings.dim() != 2:
                    raise ValueError(
                        f"'embeddings' tensor in {path} must be 2D (N, d), "
                        f"got shape {tuple(embeddings.shape)}"
                    )
                # sanity check on dimension
                if embeddings.size(1) != expected_dim:
                    raise ValueError(
                        f"Embedding dim mismatch in {path}: expected {expected_dim}, "
                        f"got {embeddings.size(1)}"
                    )
                emb_list = [embeddings[i] for i in range(embeddings.size(0))]
            elif isinstance(embeddings, list):
                # list of 1D tensors (or np arrays)
                emb_list = []
                for idx, e in enumerate(embeddings):
                    t = torch.as_tensor(e, dtype=torch.float32)
                    if t.dim() != 1:
                        raise ValueError(
                            f"Embedding at index {idx} in {path} is not 1D, got shape {tuple(t.shape)}"
                        )
                    if t.size(0) != expected_dim:
                        raise ValueError(
                            f"Embedding dim mismatch in {path} at index {idx}: "
                            f"expected {expected_dim}, got {t.size(0)}"
                        )
                    emb_list.append(t)
            else:
                raise ValueError(
                    f"Unexpected 'embeddings' type in {path}: {type(embeddings)}"
                )

            if len(emb_list) != len(protein_ids):
                raise ValueError(
                    f"Mismatch between number of protein_ids ({len(protein_ids)}) "
                    f"and embeddings ({len(emb_list)}) in {path}"
                )

            for i, pid in enumerate(protein_ids):
                emb_tensor = emb_list[i]
                emb = emb_tensor.numpy().astype("float32")

                yield example_id, {
                    "protein_id": pid,
                    "embedding": emb,
                    "model": shard_model_name,
                    "level": shard_level,
                    # If you add fields to features above, populate them here:
                    # "split": splits[i] if splits is not None else "unknown",
                    # "length": int(lengths[i]) if lengths is not None else -1,
                    # "tax_id": int(tax_ids[i]) if tax_ids is not None else -1,
                }
                example_id += 1


if __name__ == "__main__":
    from datasets import load_dataset

    ds = load_dataset(
        "your-org/profuse-embeddings-gnn-fused",
        name="default",        # the generic config name
        split="train",
    )

    print(ds[0]["protein_id"], ds[0]["embedding"].shape, ds[0]["model"], ds[0]["level"])

    # Example with custom manifest and config overrides
    ds = load_dataset(
        "your-org/profuse-embeddings-generic",
        name="default",
        split="train",
        embedding_dim=1024,
        model_name="my_custom_encoder",
        level="protein",
        manifest_file="embeddings/my_manifest.json",
    )
    print(ds[0]["protein_id"], ds[0]["embedding"].shape, ds[0]["model"], ds[0]["level"])