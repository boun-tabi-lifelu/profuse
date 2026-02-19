import torch
import json
import os
from pathlib import Path

def main():
    output_dir = Path("dummy_path")
    cache_dir = output_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    shard_path = output_dir / "shard_000.pt"
    
    ids = []
    embs = []
    
    with open("data/benchmarks/PDBch/nrPDB-GO_train.txt", "r") as f:
        for line in f:
            uid = line.strip()
            if uid:
                ids.append(uid)
                # create random sequence embedding
                # shape [L, 1280]
                embs.append(torch.randn(50, 1280))
            if len(ids) >= 100:
                break
                
    with open("data/benchmarks/PDBch/nrPDB-GO_valid.txt", "r") as f:
        for line in f:
            uid = line.strip()
            if uid:
                ids.append(uid)
                embs.append(torch.randn(50, 1280))
            if len(ids) >= 200:
                break
                
    torch.save({
        "ids": ids,
        "embeddings": embs,
        "model_name": "esm2_dummy",
        "level": "residue"
    }, shard_path)
    
    manifest = {
        "model_name": "esm2_dummy",
        "embedding_dim": 1280,
        "level": "residue",
        "shards": ["shard_000.pt"]
    }
    with open(output_dir / "manifest.json", "w") as f:
        json.dump(manifest, f)
        
    print(f"Created dummy embeddings for {len(ids)} proteins at {output_dir}")

if __name__ == "__main__":
    main()
