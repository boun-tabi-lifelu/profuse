# Issue Draft: PyTorch Version Mismatch Causes Training Instability

## Summary
Training and benchmarking workflows appear to behave differently across environments due to a PyTorch version mismatch. A setup that previously worked now requires a workaround that does not seem fully reliable.

## Reproduction Context
- Workflow: Student A benchmark training flow in this PR thread (DeepGOPlus family runs across MFO/BPO/CCO).
- Symptom pattern: previously fixed bugs resurfaced during long training jobs, and behavior differed from earlier working setups.
- Related thread note: “I suppose we are working with a different version of pytorch. The previous version was ok in my setup… The current solution doesn't feel entirely right to me.”

### What to capture when reproducing
1. Run the same training command in two environments (known-good and current) with identical config and seed.
2. Record:
   - `python --version`
   - `pip freeze | grep -E 'torch|pytorch-lightning|torchmetrics'`
   - CUDA runtime and GPU driver versions (`nvidia-smi` if applicable)
3. Compare model initialization, early-epoch logs, and any failures/warnings.

## Why the Current Workaround Seems Unreliable
- It appears to fix symptoms rather than the root compatibility issue.
- Failures resurfaced at different stages, which suggests version-sensitive behavior rather than a deterministic config bug.
- Long-running training makes regressions expensive; ad-hoc fixes are risky without a pinned compatibility matrix.

## Proposed Next Steps
- Define and pin a supported version matrix (`python`, `torch`, `lightning`, CUDA).
- Add an environment validation check at startup that reports incompatible versions clearly.
- Add a small CI smoke test for one representative training config to catch version regressions quickly.
