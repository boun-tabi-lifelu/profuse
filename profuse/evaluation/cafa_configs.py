from pathlib import Path

from typing import List


class Defaults:
    CAFA_TH_STEP = 0.01
    # Default path to the Gene Ontology OBO file
    GO_OBO_PATH = Path("data/cafa5/Train/go-basic.obo")


class Cafa_configs:
    CAFA_PARAM_TYPES = {
        "out_dir": str,  # Default: 'results'
        "ia": str,  # Default: None (optional)
        "no_orphans": bool,  # Default: False
        "norm": str,  # Default: 'cafa' (options: 'cafa', 'pred', 'gt')
        "prop": str,  # Default: 'max' (options: 'max', 'fill')
        "th_step": float,  # Default: 0.01
        "max_terms": int,  # Default: None (optional)
        "threads": int,  # Default: 4 (0 means use all cores)
    }

    VALID_CHOICES = {
        # Only restrict norm and prop, which are valid CAFA params
        "norm": {"cafa", "pred", "gt"},
        "prop": {"max", "fill"},
    }

    CAFA_METRIC_CHOICES = {
        "Fmax": ("f", "f"),  # Standard Fmax
        "Smin": ("s", "s"),  # Semantic Smin (requires IA)
        "wFmax": ("wf", "wf"),  # Weighted Fmax
        "wSmin": ("ws", "ws"),  # Weighted Smin (requires IA)
        "nAUROC": ("nauc", "nauc"),  # Normalized Area Under ROC
        "AUPR": ("aupr", "aupr"),  # Area Under PR curve
        "Coverage": ("cov", "cov"),  # Coverage
        "Threshold": ("th", "th"),  # Threshold at which best score is achieved
    }

    @staticmethod
    def validate_cafa_param(param_list, metrics=None):
        """ Validates and processes CAFA parameters from a list of strings.Also checks
        if Smin or wSmin metrics are requested and if IA file is provided. """
        result = {}
        for kv in param_list:
            if '=' not in kv:
                raise ValueError(f"Invalid format: '{kv}'. Use key=value")

            key, val = kv.split("=", 1)
            key = key.strip()
            val = val.strip()

            if key not in Cafa_configs.CAFA_PARAM_TYPES:
                raise ValueError(f"Unsupported CAFA parameter: '{key}'")

            cast = Cafa_configs.CAFA_PARAM_TYPES[key]
            try:
                val = cast(val)
            except Exception:
                raise ValueError(f"Could not convert '{val}' to expected type for '{key}'")

            if key in Cafa_configs.VALID_CHOICES and val not in Cafa_configs.VALID_CHOICES[key]:
                raise ValueError(f"Invalid value for '{key}'. Must be one of: {Cafa_configs.VALID_CHOICES[key]}")

            result[key] = val

        return result

    @staticmethod
    def check_smin_requires_ia(metrics : List[str], cafa_param=None):
        """
        Checks if Smin or wSmin is requested in metrics and if so, ensures 'ia' is present in cafa_param.
        Raises ValueError if required IA file is not provided.
        """
        if metrics and any(m.lower() == "smin" or m.lower() == "wsmin" for m in metrics):
            ia_given = False
            for param in cafa_param:
                if param.strip().split("=")[0] == "ia":
                    ia_given = True
                    break
            if not ia_given:
                raise ValueError(
                    "Smin or wSmin metric requires an Information Accretion (IA) file. Please provide it with --cafa-param ia=PATH_TO_IA_FILE.")

    @staticmethod
    def validate_cafa_metrics(metrics: List[str], cafa_param=None):
        """
        Validates the provided CAFA metrics against the defined choices.
        Also checks if Smin or wSmin requires an IA file.
        Raises ValueError if any metric is not recognized or if IA file is missing for Smin/wSmin.
        """
        if not metrics:
            return
        for metric in metrics:
            if metric not in Cafa_configs.CAFA_METRIC_CHOICES:
                raise ValueError(f"Unsupported CAFA metric: '{metric}'. Valid options are: {list(Cafa_configs.CAFA_METRIC_CHOICES.keys())}")

        Cafa_configs.check_smin_requires_ia(metrics, cafa_param)