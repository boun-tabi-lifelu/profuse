from typing import Any, Dict, List, Literal, Optional, Tuple
import torch
from profuse.models.encoders.base import BaseGOEncoder
from profuse.models.schema.inputs import BatchGOInput
from profuse.models.schema.outputs import BatchGOEmbeddingOutput
from transformers import AutoTokenizer, AutoModel
import re

def _clean_def(defn: str) -> str:
    """
    Clean GO definition string:
    - remove surrounding quotes
    - remove trailing [GOC:..., PMID:...] blocks
    """
    if not defn:
        return ""

    # Remove trailing [ ... ]
    defn = re.sub(r"\s*\[.*?\]\s*$", "", defn)

    # Remove surrounding quotes
    defn = defn.strip().strip('"')

    return defn

def load_term2desc_from_obo(obo_path: str) -> Dict[str, str]:
    """
    Utility function to load GO term descriptions from an OBO file.
    Returns a dictionary mapping GO term IDs to their descriptions.
    """
    from goatools.obo_parser import GODag

    go_dag = GODag(obo_path, optional_attrs=["def", "name"])
    term2desc = {}

    for go_id, go_term in go_dag.items():
        name = getattr(go_term, "name", "")
        defn = getattr(go_term, "defn", "")

        defn_clean = _clean_def(defn)

        if defn_clean:
            text = f"{name}. {defn_clean}" if name else defn_clean
        else:
            text = name if name else go_id

        term2desc[go_id] = text

    return term2desc
            
class SBertGOEncoder(BaseGOEncoder):
    """
    GO Encoder using Sentence-BERT or similar Transformer models to encode GO term descriptions.
    Supports caching to avoid redundant computation of embeddings.
    """
    def __init__(self,
                 model_name: str = "pritamdeka/S-BioBert-snli-multinli-stsb",
                 model_type: Literal["sbert", "bert"] = "sbert",
                 freeze: bool = True,
                 use_cache: bool = True,
                 device: Optional[str] = None,
                 term2desc: Optional[Dict[str, str]] = None,
                 obo_path: Optional[str] = None,
                 deduplicate_terms: bool = False,
                 **kwargs):
        super().__init__(**kwargs)
        self.model_name = model_name
        self.model_type = model_type
        if self.model_type not in {"sbert", "bert"}:
            raise ValueError(f"model_type must be 'sbert' or 'bert', got {model_type!r}")
        self.freeze = freeze
        self.use_cache = use_cache
        self.device_arg = device
        self.deduplicate_terms = bool(deduplicate_terms)
        self.term2desc = term2desc
        self.obo_path = obo_path
        if term2desc is None and obo_path is not None:
            print(f"Loading term2desc mapping from OBO file: {obo_path}")
            self.term2desc = load_term2desc_from_obo(obo_path)
          
        # Cache: maps description string -> embedding tensor (on CPU to save GPU memory)
        self._cache = {} 

        if self.model_type == "sbert":
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "SBertGOEncoder with model_type='sbert' requires sentence-transformers. "
                    "Install the HF extras or add sentence-transformers to your environment."
                ) from exc
            self.tokenizer = None
            self.model = SentenceTransformer(model_name)
            self.output_dim = int(self.model.get_sentence_embedding_dimension())
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name)
            self.output_dim = int(getattr(self.model.config, "hidden_size"))
        
        if freeze:
            for param in self.model.parameters():
                param.requires_grad = False

        if device is not None:
            self.to(device)
                
    def forward(self, go_input: BatchGOInput) -> BatchGOEmbeddingOutput:
        if go_input.descriptions is None:
            if self.term2desc is None:
                raise ValueError("SBertGOEncoder requires descriptions in BatchGOInput.")
            if go_input.go_terms is None:
                raise ValueError(
                    "SBertGOEncoder requires go_terms when descriptions are not provided."
                )

            # Map GO IDs to descriptions
            go_input = BatchGOInput(
                go_terms=go_input.go_terms,
                descriptions=[
                    [self.term2desc.get(go_id, "unknown") for go_id in go_list]
                    for go_list in go_input.go_terms
                ],
                ontology_graphs=go_input.ontology_graphs,
                features=go_input.features,
            )
        if self.deduplicate_terms and go_input.go_terms is not None:
            unique_terms, unique_descs = self._deduplicate_terms_and_descriptions(go_input)
            # term_ids shape matches the non-deduplicate path: List[List[str]]
            return BatchGOEmbeddingOutput(
                embeddings=self._encode_descriptions(unique_descs),
                sources=[self.model_name],
                term_ids=[[t for t in unique_terms]],
            )

        all_descs = []
        lengths = []
        
        # Flatten descriptions
        for desc_list in go_input.descriptions:
            all_descs.extend(desc_list)
            lengths.append(len(desc_list))
            
        if not all_descs:
            return BatchGOEmbeddingOutput(embeddings=torch.tensor([]), sources=[self.model_name])
            
        all_embeddings = self._encode_descriptions(all_descs)
        device = all_embeddings.device
        
        # Reshape back to (B, N, D)
        max_len = max(lengths)
        embedding_dim = all_embeddings.shape[-1]
        
        padded_embeddings = torch.zeros((len(lengths), max_len, embedding_dim), device=device, dtype=all_embeddings.dtype)
        
        current_idx = 0
        for i, length in enumerate(lengths):
            if length > 0:
                padded_embeddings[i, :length] = all_embeddings[current_idx : current_idx + length]
                current_idx += length
                
        return BatchGOEmbeddingOutput(
            embeddings=padded_embeddings,
            sources=[self.model_name],
            term_ids=go_input.go_terms,
        )

    def _encode_descriptions(self, descriptions: List[str]) -> torch.Tensor:
        if not descriptions:
            return torch.tensor([])

        device = self._device()

        final_embeddings_list = []
        descs_to_encode = []
        indices_to_update = []

        if self.use_cache:
            for i, desc in enumerate(descriptions):
                if desc in self._cache:
                    final_embeddings_list.append(self._cache[desc].to(device))
                else:
                    final_embeddings_list.append(None)
                    descs_to_encode.append(desc)
                    indices_to_update.append(i)
        else:
            descs_to_encode = descriptions
            indices_to_update = list(range(len(descriptions)))
            final_embeddings_list = [None] * len(descriptions)

        if descs_to_encode:
            if self.model_type == "sbert":
                embeddings = self.model.encode(
                    descs_to_encode,
                    convert_to_tensor=True,
                    device=str(device),
                )
                embeddings = embeddings.to(device)
            else:
                inputs = self.tokenizer(
                    descs_to_encode,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=512,
                )
                inputs = {k: v.to(device) for k, v in inputs.items()}

                with torch.set_grad_enabled(not self.freeze):
                    outputs = self.model(**inputs)
                    embeddings = self._mean_pool(outputs.last_hidden_state, inputs["attention_mask"])

            for idx_in_batch, idx_in_final in enumerate(indices_to_update):
                emb = embeddings[idx_in_batch]
                final_embeddings_list[idx_in_final] = emb
                if self.use_cache:
                    self._cache[descs_to_encode[idx_in_batch]] = emb.detach().cpu()

        return torch.stack(final_embeddings_list)

    def _deduplicate_terms_and_descriptions(self, go_input: BatchGOInput) -> Tuple[List[str], List[str]]:
        unique_terms = list(dict.fromkeys(
            go_id for go_list in go_input.go_terms for go_id in go_list
        ))

        term_to_desc = {}
        if go_input.descriptions is not None:
            for terms, descs in zip(go_input.go_terms, go_input.descriptions):
                for go_id, desc in zip(terms, descs):
                    term_to_desc.setdefault(go_id, desc)

        unique_descs = [
            term_to_desc.get(
                go_id,
                self.term2desc.get(go_id, "unknown") if self.term2desc is not None else "unknown",
            )
            for go_id in unique_terms
        ]
        return unique_terms, unique_descs

    def _device(self):
        first_param = next(iter(self.parameters()), None)
        return first_param.device if first_param is not None else torch.device(self.device_arg or "cpu")

    def _mean_pool(self, hidden_states, attention_mask):
        mask = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
        summed = torch.sum(hidden_states * mask, dim=1)
        count = torch.clamp(mask.sum(1), min=1e-9)
        return summed / count

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({
            "model_name": self.model_name,
            "model_type": self.model_type,
            "freeze": self.freeze,
            "use_cache": self.use_cache,
            "deduplicate_terms": self.deduplicate_terms,
            "obo_path": self.obo_path,
        })
        return config

if __name__ == "__main__":
    # Example usage
    encoder = SBertGOEncoder(obo_path="data/benchmarks/cafa5/go-basic.obo", use_cache=True)
    go_input = BatchGOInput(
        go_terms=[["GO:0008150", "GO:0003674"], ["GO:0019318"]]
    )
    output = encoder(go_input)
    print(output.embeddings.shape)  # Should be (2, max_len, embedding_dim)
