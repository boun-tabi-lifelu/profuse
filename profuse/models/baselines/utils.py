"""

Utility functions for baseline models.
"""

import os
import shutil
import subprocess
from typing import Dict, List
from profuse.data.dataset import ProteinDataset, ProteinRecord


def write_fasta_file(filepath: str, protein_data: Dict[str, ProteinRecord]) -> None:
    """
    Write protein sequences to a FASTA file.

    Args:
        filepath: Path where the FASTA file should be written
        protein_data: Dictionary mapping protein IDs to ProteinRecord objects
    """
    with open(filepath, "w") as f:
        for uid, record in protein_data.items():
            f.write(f">{uid}\n{record.sequence}\n")


def write_fasta_from_dataset(filepath: str, dataset: ProteinDataset) -> None:
    """
    Write protein sequences from a ProteinDataset to a FASTA file.

    Args:
        filepath: Path where the FASTA file should be written
        dataset: ProteinDataset containing protein records
    """
    write_fasta_file(filepath, dataset.records)


def check_executable(executable: str) -> str:
    """
    Check if an executable is available in the system PATH.

    Args:
        executable: Name or path of the executable to check

    Returns:
        Full path to the executable

    Raises:
        RuntimeError: If the executable is not found
    """
    if os.path.isabs(executable) and os.path.isfile(executable):
        # Absolute path provided and file exists
        return executable

    # Try to find in PATH
    executable_path = shutil.which(executable)
    if executable_path is None:
        raise RuntimeError(
            f"Executable '{executable}' not found in PATH. "
            f"Please ensure it is installed and available, or provide the full path."
        )

    return executable_path


def run_command_with_error_handling(
    cmd: List[str], operation_name: str, success_message: str = None
) -> subprocess.CompletedProcess:
    """
    Run a command with proper error handling and informative error messages.

    Args:
        cmd: Command and arguments as a list
        operation_name: Description of the operation being performed
        success_message: Optional message to print on success (if None, no message printed)

    Returns:
        Completed subprocess result

    Raises:
        RuntimeError: If the command fails with detailed error information
    """
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        if success_message:
            print(success_message)
        return result
    except subprocess.CalledProcessError as e:
        error_msg = f"Failed to {operation_name}:\n"
        error_msg += f"Command: {' '.join(cmd)}\n"
        error_msg += f"Return code: {e.returncode}\n"
        if e.stderr:
            error_msg += f"Error output: {e.stderr}\n"
        if e.stdout:
            error_msg += f"Standard output: {e.stdout}\n"
        raise RuntimeError(error_msg)
    except FileNotFoundError:
        raise RuntimeError(
            f"Executable '{cmd[0]}' not found. Please check that it is installed and in your PATH."
        )
