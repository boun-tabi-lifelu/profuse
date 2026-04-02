from __future__ import annotations

from typing import Any, Dict, Literal, Optional


LoaderProfile = Literal["auto", "standard", "low_ram"]


def resolve_loader_settings(
    *,
    loader_profile: Optional[str] = "standard",
    num_workers: Optional[int] = None,
    pin_memory: Optional[bool] = None,
    persistent_workers: Optional[bool] = None,
    prefetch_factor: Optional[int] = None,
    accelerator: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Resolve DataLoader defaults from a lightweight profile plus optional overrides.

    Profiles:
      - ``standard``: throughput-oriented defaults
      - ``low_ram``: conservative defaults for heavy precomputed residue features
      - ``auto``: treated as ``standard`` here; callers should resolve ``auto`` first
    """
    profile = (loader_profile or "standard").lower()
    if profile == "auto":
        profile = "standard"

    if profile not in {"standard", "low_ram"}:
        raise ValueError(
            f"Unknown loader_profile={loader_profile!r}. "
            "Expected 'auto', 'standard', or 'low_ram'."
        )

    use_pinned_memory = str(accelerator).lower() not in {"", "none", "cpu"}
    defaults = (
        {
            "num_workers": 0,
            "pin_memory": False,
            "persistent_workers": False,
            "prefetch_factor": None,
        }
        if profile == "low_ram"
        else {
            "num_workers": 4,
            "pin_memory": use_pinned_memory,
            "persistent_workers": True,
            "prefetch_factor": 2,
        }
    )

    resolved_num_workers = defaults["num_workers"] if num_workers is None else int(num_workers)
    resolved_pin_memory = defaults["pin_memory"] if pin_memory is None else bool(pin_memory)

    if resolved_num_workers <= 0:
        return {
            "loader_profile": profile,
            "num_workers": 0,
            "pin_memory": resolved_pin_memory,
            "persistent_workers": False,
            "prefetch_factor": None,
        }

    return {
        "loader_profile": profile,
        "num_workers": resolved_num_workers,
        "pin_memory": resolved_pin_memory,
        "persistent_workers": (
            defaults["persistent_workers"]
            if persistent_workers is None
            else bool(persistent_workers)
        ),
        "prefetch_factor": (
            defaults["prefetch_factor"]
            if prefetch_factor is None
            else int(prefetch_factor)
        ),
    }
