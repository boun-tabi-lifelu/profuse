"""Build missing PDBch graph files once, before concurrent training runs, so that two runs never write the same .pt.
Iterates every train/val/test record of MFO, BPO and CCO through StructureDataset.__getitem__, which builds lazily.
Graphs are aspect-independent (labels come from the record, not from the cached graph)."""
import logging
import time

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from paths import OUT, PDBCH_DIR, ROOT
from profuse.data.modules.datamodule import ProteinDataModule
from profuse.utils.hydra_plugins import register_experiments_searchpath

logging.basicConfig(level=logging.WARNING, format="[%(asctime)s] %(name)s %(message)s")
register_experiments_searchpath()
(OUT / "logs").mkdir(parents=True, exist_ok=True)


class Safe(torch.utils.data.Dataset):
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        try:
            self.ds[i]
            return (i, None)
        except Exception as e:  # report, don't stop
            return (i, f"{self.ds.records[i].uid}: {type(e).__name__}: {e}")


with initialize_config_dir(config_dir=str(ROOT / "profuse/conf"), version_base="1.1"):
    for aspect in ["MFO", "BPO", "CCO"]:
        cfg = compose("train", overrides=["dataset=pdb", f"dataset.aspect={aspect}", f"dataset.source={PDBCH_DIR}",
                                          f"dataset.label_map_path={OUT}/logs/prebuild_label_map_{aspect}.json"])
        kw = OmegaConf.to_container(cfg.dataset, resolve=True)
        for k in ("_target_", "_recursive_", "_convert_"):
            kw.pop(k, None)
        dm = ProteinDataModule(**kw)
        dm.setup()
        for split, ds in (("train", dm._train), ("val", dm._val), ("test", dm._test)):
            t, errs = time.time(), []
            dl = torch.utils.data.DataLoader(Safe(ds), batch_size=8, num_workers=32, collate_fn=lambda b: b)
            for batch in dl:
                errs += [e for _, e in batch if e]
            print(f"{aspect} {split}: n={len(ds)} errors={len(errs)} {time.time() - t:.0f}s", flush=True)
            for e in errs[:20]:
                print("  ERR", e, flush=True)
print("PREBUILD_DONE", flush=True)
