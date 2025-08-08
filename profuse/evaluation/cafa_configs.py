from pathlib import Path
from dataclasses import dataclass
from typing import List


@dataclass
class CAFA_DEFAULTS:
    CAFA_TH_STEP = 0.001                             # Default threshold step for CAFA metrics
    GO_OBO_PATH = Path("../../data/cafa5/go-basic.obo")    # Default path to the Gene Ontology OBO file
    IA_PATH = Path("../../data/cafa5/IA.txt")              # Default path to the Information Accretion (IA) file


@dataclass
class CafaConfigs:
    """ Configuration class for CAFA evaluation parameters and metrics."""

    # Default parameters for CAFA evaluation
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
        # Only restricts norm and prop, which are valid CAFA params
        "norm": {"cafa", "pred", "gt"},
        "prop": {"max", "fill"},
    }

    CAFA_METRIC_CHOICES = {
        "Fmax",
        "Smin",
        "Fmicro",
        "wFmax",
        "wSmin",
        "FCoverage",
        "SCoverage",
        "FmicroCoverage",
        "FmicroWCoverage",
        "FTau",
        "STau",
        "FmicroTau",
        "FmicroWTau",
        "AUPR",
        "AUPRmicro"
    }

    """ CAFA metric choices with their corresponding keys and values. They are just extracted from 
    cafaeval's best DataFrame"""
    CAFA_READY_METRIC_CHOICES = {
        "Fmax": ("f", "f"),  # Standard Fmax
        "Smin": ("s", "s"),  # Semantic Distance Smin (requires IA)
        "Fmicro": ("f_micro", "f_micro"),  # Micro F-score
        "wFmax": ("f", "f_w"),  # Weighted Fmax
        "wSmin": ("s", "s_w"),  # Weighted Semantic Distance Smin (requires IA)
        "FCov": ("f", "cov"),  # F-score Coverage or weighted F-score Coverage both are same
        "SCov": ("s", "cov"),  # Semantic Distance Coverage
        "FmicroCov": ("f_micro","cov"),  # Micro F-score Coverage
        "FmicroWCov": ("f_micro_w", "cov")  # Weighted Micro F-score Coverage
    }

    CAFA_TAU_METRICS = {
        "FTau": "f",  # F-score threshold at which best score is achieved
        "STau": "s",  # Semantic Distance threshold at which best score is achieved
        "FmicroTau": "f_micro",  # Micro F-score threshold at which best score is achieved
        "FmicroWTau": "f_micro_w"  # Weighted Micro F-score threshold at which best score is achieved
    }


    CAFA_METRIC_CHOICES_TO_CALCULATE = {
        "AUPR",
        "AUPRmicro"
    }


    @staticmethod
    def validate_cafa_param(param_list):
        """
        Validates and processes CAFA parameters from a list of strings.
        Args:
            param_list: List of CAFA parameters in the format "key=value"
        Returns:
            Dictionary of validated CAFA parameters
        Raises:
            ValueError: If any parameter is not recognized
        """
        result = {}
        for kv in param_list:
            if '=' not in kv:
                raise ValueError(f"Invalid format: '{kv}'. Use key=value")

            key, val = kv.split("=", 1)
            key = key.strip()
            val = val.strip()

            if key not in CafaConfigs.CAFA_PARAM_TYPES:
                raise ValueError(f"Unsupported CAFA parameter: '{key}'")

            cast = CafaConfigs.CAFA_PARAM_TYPES[key]
            try:
                val = cast(val)
            except Exception:
                raise ValueError(f"Could not convert '{val}' to expected type for '{key}'")

            if key in CafaConfigs.VALID_CHOICES and val not in CafaConfigs.VALID_CHOICES[key]:
                raise ValueError(f"Invalid value for '{key}'. Must be one of: {CafaConfigs.VALID_CHOICES[key]}")

            result[key] = val

        return result

    @staticmethod
    def check_weighted_s_metrics_requires_ia(metrics : List[str], cafa_param={}):
        """
        Checks if IA file is present when weighted or s metrics are requested
        Raises ValueError if required IA file is not provided.
        Args:
            metrics: List of CAFA metrics to evaluate
            cafa_param: Dictionary of validated CAFA parameters
        Returns:
            None
        Raises:
            ValueError: If s or weighted metrics are requested but IA file is not provided.
        """
        if metrics and any(("w" in m.lower() or "s" in m.lower()) for m in metrics):
            ia_given = "ia" in cafa_param
            if not ia_given:
                raise ValueError(
                    "'w'(wFmax etc.)  and 's'(smin etc.) metrics require an IA file. Please provide the 'IA' file parameter in CAFA parameters."
                )
    @staticmethod
    def validate_cafa_metrics(metrics: List[str], cafa_param={}):
        """
        Validates the provided CAFA metrics against the defined choices.
        Also checks if Smin or wSmin requires an IA file.
        Raises ValueError if any metric is not recognized or if IA file is missing for Smin/wSmin.
        Args:
            metrics: List of CAFA metrics to evaluate
            cafa_param: Dictionary of validated CAFA parameters
        Returns:
            None
        Raises:
            ValueError: If any metric is not recognized or if IA file is missing for weighted or s metrics.
        """
        if not metrics:
            return
        for metric in metrics:
            if metric not in CafaConfigs.CAFA_METRIC_CHOICES:
                raise ValueError(f"Unsupported CAFA metric: '{metric}'. Valid options are: {list(CafaConfigs.CAFA_METRIC_CHOICES)}")

        CafaConfigs.check_weighted_s_metrics_requires_ia(metrics, cafa_param)