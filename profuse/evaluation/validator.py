"""
Validators for evaluation commands and parameters.
"""
from pathlib import Path
from typing import Optional, List, Union
import click


class EvaluationValidator:
    """Validator for benchmark command parameters."""

    ValidRelationChoices = [
        "is_a",
        "part_of"
    ]

    ValidNormChoices = [
        "cafa",
        "pred"
    ]

    ValidPropagationChoices = [
        "max",
        "fill"
    ]

    ValidBenchmarkChoices = [
        #todo add necessary benchmark datasets
        "cafa5",
        "pdbch"
    ]

    @classmethod
    def validate_evaluate_param(cls, ground_truth, ia_file, go_obo, go_obo_version, valid_rel, propagate_mode, norm,
                                output_file):
        """
        Validate parameters for the evaluation command.
        """

        cls.validate_ground_truth_file(ground_truth)

        # These do not have defaults so check before validating
        if go_obo is not None:
            cls.validate_go_obo_file(go_obo)
        if go_obo_version is not None:
            cls.validate_go_obo_version(go_obo_version)
        if ia_file is not None:
            cls.validate_ia_file(ia_file)
        cls.validate_relations(valid_rel)
        cls.validate_propagate_mode(propagate_mode)
        cls.validate_norm(norm)
        cls.validate_output_file(output_file)

    @classmethod
    def validate_benchmark_param(cls, name, ia_file, go_obo, go_obo_version, valid_rel, propagate_mode, norm,
                                 output_file):
        """
        Validate parameters for the benchmark command.
        """
        cls.validate_benchmark_dataset_name(name)

        # These do not have defaults so check before validating
        if go_obo is not None:
            cls.validate_go_obo_file(go_obo)
        if go_obo_version is not None:
            cls.validate_go_obo_version(go_obo_version)
        if ia_file is not None:
            cls.validate_ia_file(ia_file)
        cls.validate_relations(valid_rel)
        cls.validate_propagate_mode(propagate_mode)
        cls.validate_norm(norm)
        cls.validate_output_file(output_file)

    @classmethod
    def validate_ground_truth_file(cls, path_to_gt: Union[str, Path]):
        """
        Validate the ground truth file path.

        Args:
            path_to_gt (Union[str, Path]): Path to the ground truth file.
        """
        if isinstance(path_to_gt, str):
            path_to_gt = Path(path_to_gt)

        if not path_to_gt.exists():
            raise click.BadParameter(f"Ground truth file {path_to_gt} does not exist.")
        return path_to_gt

    @classmethod
    def validate_ia_file(cls, ia_file: Union[str, Path]):
        """
        Validate the input file for the IA command.

        Args:
            path_to_ia (Union[str, Path]): Path to the input file.

        Returns:
            Optional[Path]: Validated path to the input file.
        """
        if isinstance(ia_file, str):
            path_to_ia = Path(ia_file)

        if not path_to_ia.exists():
            raise click.BadParameter(f"Input file {path_to_ia} does not exist.")

    @classmethod
    def validate_relations(cls, relations: str) -> List[str]:
        """
        Validate the relations parameter.

        Args:
            relations (str): Comma-separated list of relations.

        Returns:
            List[str]: List of validated relations.
        """
        relation_list = [rel.strip() for rel in relations.split(",")]
        for rel in relation_list:
            if rel not in cls.ValidRelationChoices:
                raise click.BadParameter(
                    f"Invalid relation: {rel}. Valid choices are: {', '.join(cls.ValidRelationChoices)}")

        return relation_list

    @classmethod
    def validate_propagate_mode(cls, propagate_mode: str):
        """
        Validate the propagation mode parameter.

        Args:
            propagate_mode (str): Propagation mode.

        Returns:
            str: Validated propagation mode.
        """
        if propagate_mode not in cls.ValidPropagationChoices:
            raise click.BadParameter(
                f"Invalid propagation mode: {propagate_mode}. Valid choices are: {', '.join(cls.ValidPropagationChoices)}")

        return propagate_mode

    @classmethod
    def validate_norm(cls, norm: str) -> str:
        """
        Validate the normalization parameter.

        Args:
            norm (str): Normalization method.

        Returns:
            str: Validated normalization method.
        """
        if norm not in cls.ValidNormChoices:
            raise click.BadParameter(
                f"Invalid normalization method: {norm}. Valid choices are: {', '.join(cls.ValidNormChoices)}")

        return norm

    @classmethod
    def validate_go_obo_version(cls, version: str):
        """
        Validate the GO OBO version string.

        Args:
            version (str): GO OBO version string.

        Returns:
            str: Validated version string.
        """
        # Example: Accept only numeric versions like '2023-07-01', '2024-01-15', etc.
        import re
        if not version or not re.match(r"^\d{4}-\d{2}-\d{2}$", version):
            raise click.BadParameter(
                f"Invalid GO OBO version: {version}. Please provide a valid version string (e.g., '2023-07-01').")
        return version

    @classmethod
    def validate_go_obo_file(cls, path_to_obo: Union[str, Path]):
        """
        Validate the GO OBO file path.

        Args:
            path_to_obo (Union[str, Path]): Path to the GO OBO file.

        Returns:
            Path: Validated path to the GO OBO file.
        """
        if isinstance(path_to_obo, str):
            path_to_obo = Path(path_to_obo)
        if not path_to_obo.exists():
            raise click.BadParameter(f"GO OBO file {path_to_obo} does not exist.")
        return path_to_obo

    @classmethod
    def validate_output_file(cls, output_file: Union[str, Path]) -> Path:
        pass
        # todo not to sure if this is needed

    @classmethod
    def validate_benchmark_dataset_name(cls, dataset_name: str) -> str:
        """
        Validate the dataset name.

        Args:
            dataset_name (str): Name of the dataset.

        Returns:
            str: Validated dataset name.
        """
        if dataset_name not in cls.ValidBenchmarkChoices:
            raise click.BadParameter(
                f"Invalid dataset name: {dataset_name}. Valid choices are: {', '.join(cls.ValidBenchmarkChoices)}")
        return dataset_name

