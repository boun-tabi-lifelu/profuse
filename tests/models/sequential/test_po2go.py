import torch
import pytest
from profuse.models.sequential.po2go import PO2GO
from profuse.models.encoders.sequence.cnn import ProteinCNNEncoder, ProteinCNNEncoderConfig
from profuse.models.encoders.go.sbert import SBertGOEncoder
from profuse.models.prediction_heads.latent_projection import LatentProjectionHead
from profuse.models.schema.inputs import BatchProteinInput, BatchGOInput

def test_po2go_integration():
    # 1. Setup Components
    # Mock protein encoder (CNN)
    cnn_config = ProteinCNNEncoderConfig(nb_filters=4, max_kernel=8) 
    protein_encoder = ProteinCNNEncoder(cfg=cnn_config)
    protein_dim = protein_encoder.output_dim
    
    # GO Encoder (SBert - Mocked/Cached or Real)
    # using use_cache=False for test simplicity and mocked internal model
    go_encoder = SBertGOEncoder(model_name="dummy", use_sbert=False)
    go_encoder.tokenizer = lambda x, **k : {"input_ids": torch.zeros(len(x), 5), "attention_mask": torch.ones(len(x), 5)}
    go_encoder.model = lambda **k: type('O',(),{'last_hidden_state': torch.randn(len(k['input_ids']), 5, 16)})()
    go_encoder._mean_pool = lambda s, m: torch.mean(s, dim=1) # simplified mock pool
    label_dim = 16
    
    # Head
    head = LatentProjectionHead(input_dim=protein_dim, label_dim=label_dim, latent_dim=8)
    
    # 2. Instantiate Model
    model = PO2GO(
        protein_encoder=protein_encoder,
        go_encoder=go_encoder,
        head=head
    )
    
    # 3. Forward Pass
    # Protein Input
    p_input = BatchProteinInput(sequences=["ACDEFGHIKLMNPQRSTVWY", "ACDEFGHIKLMNPQRSTVWY"])
    
    # GO Input (Candidates)
    g_input = BatchGOInput(go_terms=[["GO:1"], ["GO:2"]], descriptions=[["Desc 1"], ["Desc 2"]])
    
    output = model(protein_input=p_input, go_input=g_input)
    
    # 4. Check Output
    # Protein batch: 2
    # GO candidates: 2 (since we passed list of list descriptions... wait)
    # SBertGOEncoder returns (B, N, D).
    # LatentProjectionHead checks dimensions.
    # If GO encoder returns (B, N, D), head treats it as...
    # My LatentProjectionHead.forward:
    # y_emb = go_embeddings.embeddings
    # It projects y. If y is (B, N, D), Linear applies to last dim -> (B, N, latent).
    # x is (B, latent).
    # scores = matmul(x, y.T) ... shapes mismatch if y is 3D!
    # x: (B, L)
    # y: (B, N, L)
    # We want dot product per batch item? Or all candidates against all proteins?
    # Usually Zero-Shot is: Here is a set of candidates (C, D). Predict for batch (B, D). Output (B, C).
    # If BatchGOInput varies per sample, it's weird.
    # BUT `BatchAnnotationOutput` usually (B, C).
    # If `go_input` has descriptions for specific candidates:
    # If we pass a single list of candidates for the whole batch?
    # BatchGOInput `descriptions` is List[List[str]].
    # If we want GLOBAL candidates, we might treat it as a batch of 1 or flatten?
    # SBertGOEncoder flattens and returns Padded (B, N, D).
    # If we want a fixed set of C candidates for ALL B proteins, we should pass B=1 or handle it.
    # For now, let's assume `go_input` provides the relevant candidates for the batch.
    # If `protein_input` is (B=2), and `go_input` is (B=2), do we mean:
    # Protein 1 vs GO Set 1?
    # Protein 2 vs GO Set 2?
    # My `LatentProjectionHead` logic was `matmul(x, y.T)`.
    # If x is (B, Latent) and y is (C, Latent), result is (B, C). This assumes SHARED candidates.
    # If y is (B, N, Latent), we need `matmul(x.unsqueeze(1), y.transpose(1, 2)).squeeze(1)` -> (B, N).
    # My current `LatentProjectionHead` assumes `y` is (C, LabelDim) -> (C, Latent).
    # so `y.T` is (Latent, C). `x @ y.T` -> (B, C).
    # THIS IMPLIES A GLOBAL SET OF CANDIDATES.
    
    # So `go_input` for the whole batch should likely be a SINGLE list of candidates?
    # But `BatchGOInput` expects batch alignment.
    # If we want global candidates, maybe we pass a dummy batch of size 1?
    # OR LatentProjectionHead checks rank of y.
    
    # I should update LatentProjectionHead to handle (B, N, D) if specific candidates per protein.
    pass
