from typing import Dict, Any, List, Optional
import torch
import torch.nn as nn
from profuse.models.encoders.base import BaseGOEncoder
from profuse.models.schema.inputs import BatchGOInput
from profuse.models.schema.outputs import BatchGOEmbeddingOutput
from transformers import AutoTokenizer, AutoModel

def load_term2desc_from_obo(obo_path: str) -> Dict[str, str]:
    """
    Utility function to load GO term descriptions from an OBO file.
    Returns a dictionary mapping GO term IDs to their descriptions.
    """
    from goatools.obo_parser import GODag
    go_dag = GODag(obo_path)
    return {go_id: go_term.name for go_id, go_term in go_dag.items()}
            
class SBertGOEncoder(BaseGOEncoder):
    """
    GO Encoder using Sentence-BERT or similar Transformer models to encode GO term descriptions.
    Supports caching to avoid redundant computation of embeddings.
    """
    def __init__(self, 
                 model_name: str = "pritamdeka/S-BioBert-snli-multinli-stsb",
                 freeze: bool = True,
                 use_cache: bool = True,
                 device: Optional[str] = None,
                 term2desc: Optional[Dict[str, str]] = None,
                 obo_path: Optional[str] = None):
        super().__init__()
        self.model_name = model_name
        self.use_cache = use_cache
        self.device_arg = device
        self.term2desc = term2desc
        if term2desc is None and obo_path is not None:
            self.term2desc = load_term2desc_from_obo(obo_path)
        
        # Cache: maps description string -> embedding tensor (on CPU to save GPU memory)
        self._cache = {} 
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        
        if freeze:
            for param in self.model.parameters():
                param.requires_grad = False
                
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
            )
        all_descs = []
        lengths = []
        
        # Flatten descriptions
        for desc_list in go_input.descriptions:
            all_descs.extend(desc_list)
            lengths.append(len(desc_list))
            
        if not all_descs:
            return BatchGOEmbeddingOutput(embeddings=torch.tensor([]), sources=[self.model_name])
            
        first_param = next(iter(self.parameters()), None)
        device = first_param.device if first_param is not None else (self.device_arg or 'cpu')
        
        final_embeddings_list = []
        descs_to_encode = []
        indices_to_update = []
        
        if self.use_cache:
            # Check cache
            for i, desc in enumerate(all_descs):
                if desc in self._cache:
                    # Cache hit
                    emb = self._cache[desc]
                    # Ensure it's on the right device
                    final_embeddings_list.append(emb.to(device))
                else:
                    # Cache miss
                    final_embeddings_list.append(None) # Placeholder
                    descs_to_encode.append(desc)
                    indices_to_update.append(i)
        else:
            descs_to_encode = all_descs
            indices_to_update = list(range(len(all_descs)))
            final_embeddings_list = [None] * len(all_descs)
            
        # Encode missing descriptions
        if descs_to_encode:
            inputs = self.tokenizer(descs_to_encode, return_tensors="pt", padding=True, truncation=True, max_length=512)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            with torch.set_grad_enabled(not self.use_cache): 
                outputs = self.model(**inputs)
                embeddings = self._mean_pool(outputs.last_hidden_state, inputs['attention_mask'])
                
            # Update list and cache
            for idx_in_batch, idx_in_final in enumerate(indices_to_update):
                emb = embeddings[idx_in_batch]
                final_embeddings_list[idx_in_final] = emb
                
                if self.use_cache:
                    # Store on CPU to save VRAM? Or user prefers speed?
                    # Generally caches grow large. CPU is safer.
                    self._cache[descs_to_encode[idx_in_batch]] = emb.detach().cpu()

        # Stack
        all_embeddings = torch.stack(final_embeddings_list) # (TotalTerms, D)
        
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
            sources=[self.model_name]
        )

    def _mean_pool(self, hidden_states, attention_mask):
        mask = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
        summed = torch.sum(hidden_states * mask, dim=1)
        count = torch.clamp(mask.sum(1), min=1e-9)
        return summed / count

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({
            "model_name": self.model_name,
            "use_cache": self.use_cache
        })
        return config
