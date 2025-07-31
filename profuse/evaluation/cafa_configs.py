from pathlib import Path
from dataclasses import dataclass
from typing import List


@dataclass
class CAFA_DEFAULTS:
    CAFA_TH_STEP = 0.001                             # Default threshold step for CAFA metrics
    GO_OBO_PATH = Path("data/cafa5/go-basic.obo")    # Default path to the Gene Ontology OBO file
    IA_PATH = Path("data/cafa5/IA.txt")              # Default path to the Information Accretion (IA) file


@dataclass
class CAFA_CONFIGS:
    CAFA_PARAM_TYPES = {
        "out_dir": str,     # Output directory for CAFA results
        "ia": str,          # Path to the Information Accretion (IA) file
        "no_orphans": bool, # Whether to ignore orphan terms
        "norm": str,        # Normalization method for CAFA metrics (options: 'cafa', 'pred', 'gt')
        "prop": str,        # Propagation method for CAFA metrics (options: 'max', 'fill')
        "th_step": float,   # Threshold step for CAFA metrics
        "max_terms": int,   # Maximum number of terms to evaluate
        "threads": int,     # Number of threads to use for CAFA evaluation (0 means use all cores)
    }

    VALID_CHOICES = {
        # Only restrict norm and prop, which are valid CAFA params
        "norm": {"cafa", "pred", "gt"},
        "prop": {"max", "fill"},
    }

    CAFA_METRIC_CHOICES = {
        "Fmax": ("f", "f"),         # Standard Fmax
        "Smin": ("s", "s"),         # Semantic Distance Smin (requires IA)
        "Fmicro": ("f_micro", "f_micro"), # Micro F-score
        "wFmax": ("f", "f_w"),      # Weighted Fmax
        "wSmin": ("s", "s_w"),      # Weighted Semantic Distance Smin (requires IA)
        "nAUROC": ("nauc", "nauc"), # Normalized Area Under ROC
        "AUPR": ("aupr", "aupr"),   # Area Under PR curve
        "Coverage": ("cov", "cov"), # Coverage
        "Threshold": ("th", "th"),  # Threshold at which best score is achieved
    }

    @staticmethod
    def validate_cafa_param(param_list, metrics=None):
        """
        Validates and processes CAFA parameters from a list of strings.
        Also checks if Smin or wSmin metrics are requested and if IA file is provided.
        Args:
            param_list: List of CAFA parameters in the format "key=value"
            metrics: List of CAFA metrics to evaluate
        Returns:
            Dictionary of validated CAFA parameters
        Raises:
            ValueError: If any parameter is not recognized or if IA file is missing for Smin/wSmin.
        """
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

            if key in CAFA_CONFIGS.VALID_CHOICES and val not in CAFA_CONFIGS.VALID_CHOICES[key]:
                raise ValueError(f"Invalid value for '{key}'. Must be one of: {CAFA_CONFIGS.VALID_CHOICES[key]}")

            result[key] = val

        return result

    @staticmethod
    def check_smin_requires_ia(metrics : List[str], cafa_param=None):
        """
        Checks if Smin or wSmin is requested in metrics and if so, ensures 'ia' is present in cafa_param.
        Raises ValueError if required IA file is not provided.
        Args:
            metrics: List of CAFA metrics to evaluate
            cafa_param: Dictionary of CAFA parameters
        Returns:
            None
        Raises:
            ValueError: If Smin or wSmin is requested in metrics and if so, ensures 'ia' is present in cafa_param.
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
        Args:
            metrics: List of CAFA metrics to evaluate
            cafa_param: Dictionary of CAFA parameters
        Returns:
            None
        Raises:
            ValueError: If any metric is not recognized or if IA file is missing for Smin/wSmin.
        """
        if not metrics:
            return
        for metric in metrics:
            if metric not in CAFA_CONFIGS.CAFA_METRIC_CHOICES:
                raise ValueError(f"Unsupported CAFA metric: '{metric}'. Valid options are: {list(CAFA_CONFIGS.CAFA_METRIC_CHOICES.keys())}")

        CAFA_CONFIGS.check_smin_requires_ia(metrics, cafa_param)