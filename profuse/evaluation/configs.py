from pathlib import Path


class Defaults:
    CAFA_TH_STEP = 0.01
    # Default path to the Gene Ontology OBO file
    GO_OBO_PATH = Path("data/cafa5/Train/go-basic.obo")


class Configs:
    CAFA_PARAM_TYPES = {
        "th_step": float,
        "beta": float,
        "ont_type": str,
        "mode": str,
        "naive_baseline": lambda v: v.lower() in ("1", "true", "yes")
    }

    VALID_CHOICES = {
        "ont_type": {"MF", "BP", "CC"},
        "mode": {"full", "partial"}
    }

    METRIC_CHOICES = {
        "Fmax": ("f", "f"),
        "Smin": ("s", "s"),
        "wFmax": ("wf", "wf"),
        "wSmin": ("ws", "ws"),
    }

    @staticmethod
    def validate_cafa_param(param_list):
        result = {}
        for kv in param_list:
            if '=' not in kv:
                raise ValueError(f"Invalid format: '{kv}'. Use key=value")

            key, val = kv.split("=", 1)
            key = key.strip()
            val = val.strip()

            if key not in Configs.CAFA_PARAM_TYPES:
                raise ValueError(f"Unsupported CAFA parameter: '{key}'")

            cast = Configs.CAFA_PARAM_TYPES[key]
            try:
                val = cast(val)
            except Exception:
                raise ValueError(f"Could not convert '{val}' to expected type for '{key}'")

            if key in Configs.VALID_CHOICES and val not in Configs.VALID_CHOICES[key]:
                raise ValueError(f"Invalid value for '{key}'. Must be one of: {Configs.VALID_CHOICES[key]}")

            result[key] = val

        return result
