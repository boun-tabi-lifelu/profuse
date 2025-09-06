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
        Args:
            ground_truth (Union[str, Path]): Path to the ground truth file.
            ia_file (Union[str, Path]): Path to the input file for IA command.
            go_obo (Optional[Union[str, Path]]): Path to the GO OBO file.
            go_obo_version (Optional[str]): GO OBO version string.
            valid_rel (str): Comma-separated list of valid relations.
            propagate_mode (str): Propagation mode.
            norm (str): Normalization method.
            output_file (Union[str, Path]): Path to the output file.
        Raises:
            click.BadParameter: If any validation fails.
        """

        cls.validate_ground_truth_file(ground_truth)
        cls.common_validations(ia_file, go_obo, go_obo_version, valid_rel, propagate_mode, norm, output_file)

    @classmethod
    def validate_benchmark_param(cls, ia_file, go_obo, go_obo_version, valid_rel, propagate_mode, norm,
                                 output_file):
        """
        Validate parameters for the benchmark command.
        Args:
            name (str): Name of the benchmark dataset.
            ia_file (Union[str, Path]): Path to the input file for IA command.
            go_obo (Optional[Union[str, Path]]): Path to the GO OBO file.
            go_obo_version (Optional[str]): GO OBO version string.
            valid_rel (str): Comma-separated list of valid relations.
            propagate_mode (str): Propagation mode.
            norm (str): Normalization method.
            output_file (Union[str, Path]): Path to the output file.
        Raises:
            click.BadParameter: If any validation fails.
        """
        cls.common_validations(ia_file, go_obo, go_obo_version, valid_rel, propagate_mode, norm, output_file)


    @classmethod
    def common_validations(
            cls, ia_file, go_obo, go_obo_version, valid_rel, propagate_mode, norm, output_file):
        """
        Common validations for both evaluate and benchmark commands.
        Args:
            ia_file (Union[str, Path]): Path to the input file for IA command.
            go_obo (Optional[Union[str, Path]]): Path to the GO OBO file.
            go_obo_version (Optional[str]): GO OBO version string.
            valid_rel (str): Comma-separated list of valid relations.
            propagate_mode (str): Propagation mode.
            norm (str): Normalization method.
            output_file (Union[str, Path]): Path to the output file.
        Raises:
            click.BadParameter: If any validation fails.
        """

        # These do not have defaults so check before validating
        if go_obo is not None:
            cls.validate_go_obo_file(go_obo)
        if go_obo_version is not None:
            cls.validate_go_obo_version(go_obo_version)
        if go_obo is None and go_obo_version is None:
            # if neither go_obo nor go_obo_version is provided, raise an error
            raise click.BadParameter("Either go_obo or go_obo_version must be provided.")
        if ia_file is not None:
            cls.validate_ia_file(ia_file)
        cls.validate_relations(valid_rel)
        cls.validate_propagate_mode(propagate_mode)
        cls.validate_norm(norm)
        cls.validate_output_file(output_file)

    @classmethod
    def validate_ground_truth_file(cls, ground_truth: Union[str, Path]):
        """
        Validate the ground truth file path.
        Args:
            ground_truth (Union[str, Path]): Path to the ground truth file or dataset
        Raises:
            click.BadParameter: If the ground truth file does not exist or is invalid.
        """
        if isinstance(ground_truth, str):
            # Check if it's a file path (TSV/CSV)
            if ground_truth.endswith(".tsv") or ground_truth.endswith(".csv"):
                if not Path(ground_truth).exists():
                    raise click.BadParameter(f"Ground truth file {ground_truth} does not exist.")
            else:
                # Assume it's a dataset path/name - validate it exists
                dataset_path = Path(ground_truth)
                if dataset_path.exists():
                    # It's a valid path, could be a dataset directory or file
                    if dataset_path.is_file() and not ground_truth.endswith((".json", ".pkl")):
                        raise click.BadParameter(f"Ground truth file {ground_truth} must be a .tsv, .csv, .json, or .pkl file.")
                else:
                    # Could be a dataset name that will be resolved later by the manager
                    # Just check it's not empty and is a reasonable string
                    if not ground_truth.strip():
                        raise click.BadParameter("Ground truth parameter cannot be empty.")

        elif isinstance(ground_truth, Path):
            if not ground_truth.exists():
                raise click.BadParameter(f"Ground truth path {ground_truth} does not exist.")
        else:
            raise click.BadParameter("Ground truth must be a file path or dataset name.")
    @classmethod
    def validate_ia_file(cls, ia_file: Union[str, Path]):
        """
        Validate the input file for the IA command.

        Args:
            path_to_ia (Union[str, Path]): Path to the input file.
        Raises:
            click.BadParameter: If the input file does not exist.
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
        Raises:
            click.BadParameter: If the propagation mode is invalid.
        """
        if propagate_mode not in cls.ValidPropagationChoices:
            raise click.BadParameter(
                f"Invalid propagation mode: {propagate_mode}. Valid choices are: {', '.join(cls.ValidPropagationChoices)}")


    @classmethod
    def validate_norm(cls, norm: str):
        """
        Validate the normalization parameter.

        Args:
            norm (str): Normalization method.
        Raises:
            click.BadParameter: If the normalization method is invalid.
        """
        if norm not in cls.ValidNormChoices:
            raise click.BadParameter(
                f"Invalid normalization method: {norm}. Valid choices are: {', '.join(cls.ValidNormChoices)}")

    @classmethod
    def validate_go_obo_version(cls, version: str):
        """
        Validate the GO OBO version string.

        Args:
            version (str): GO OBO version string.
        Raises:
            click.BadParameter: If the version string is invalid.
        """

        # Example: Accept only numeric versions like '2023-07-01', '2024-01-15', etc.
        import re
        if not version or not re.match(r"^\d{4}-\d{2}-\d{2}$", version):
            raise click.BadParameter(
                f"Invalid GO OBO version: {version}. Please provide a valid version string (e.g., '2023-07-01').")


    @classmethod
    def validate_go_obo_file(cls, path_to_obo: Union[str, Path]) -> None:
        """
        Validate the GO OBO file path.

        Args:
            path_to_obo (Union[str, Path]): Path to the GO OBO file.
        Raises:
            click.BadParameter: If the GO OBO file does not exist.
        """
        if isinstance(path_to_obo, str):
            path_to_obo = Path(path_to_obo)
        if not path_to_obo.exists():
            raise click.BadParameter(f"GO OBO file {path_to_obo} does not exist.")

    @classmethod
    def validate_output_file(cls, output_file: Union[str, Path]) -> Path:
        pass
        # todo not to sure if this is needed

    @classmethod
    def validate_benchmark_dataset_name(cls, dataset_name: str):
        """
        Validate the dataset name.

        Args:
            dataset_name (str): Name of the dataset.
        Raises:
            click.BadParameter: If the dataset name is invalid.
        """
        if dataset_name not in cls.ValidBenchmarkChoices:
            raise click.BadParameter(
                f"Invalid dataset name: {dataset_name}. Valid choices are: {', '.join(cls.ValidBenchmarkChoices)}")
