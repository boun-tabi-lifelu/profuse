"""Input validation utilities."""

import re
from typing import Optional

from ..config import get_settings

settings = get_settings()

# Standard amino acid alphabet
STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
EXTENDED_AA = STANDARD_AA | {"X", "U", "O"}  # Include X (unknown), U (selenocysteine), O (pyrrolysine)


def validate_protein_sequence(sequence: str, allow_extended: bool = True) -> tuple[bool, Optional[str]]:
    """
    Validate a protein sequence.
    
    Args:
        sequence: Protein sequence to validate
        allow_extended: Whether to allow extended amino acids (X, U, O)
    
    Returns:
        Tuple of (is_valid, error_message)
    """
    if not sequence:
        return False, "Sequence cannot be empty"
    
    # Remove whitespace
    sequence = sequence.strip().upper()
    
    print(settings.max_sequence_length)
    # Check length
    if len(sequence) > settings.max_sequence_length:
        return False, f"Sequence too long (max {settings.max_sequence_length:,} residues, got {len(sequence):,})"
    
    if len(sequence) < 10:
        return False, f"Sequence too short (min 10 residues, got {len(sequence)})"
    
    # Check valid amino acids
    allowed = EXTENDED_AA if allow_extended else STANDARD_AA
    invalid_chars = set(sequence) - allowed
    
    if invalid_chars:
        return False, f"Invalid amino acids: {', '.join(sorted(invalid_chars))}"
    
    return True, None


def validate_go_id(go_id: str) -> tuple[bool, Optional[str]]:
    """
    Validate a GO term ID.
    
    Args:
        go_id: GO term ID to validate (e.g., "GO:0000166")
    
    Returns:
        Tuple of (is_valid, error_message)
    """
    pattern = r"^GO:\d{7}$"
    
    if not re.match(pattern, go_id):
        return False, f"Invalid GO ID format (expected GO:0000000, got {go_id})"
    
    return True, None


def validate_uniprot_id(uniprot_id: str) -> tuple[bool, Optional[str]]:
    """
    Validate a UniProt accession ID.
    
    Args:
        uniprot_id: UniProt ID to validate
    
    Returns:
        Tuple of (is_valid, error_message)
    """
    # UniProt accession format: [OPQ][0-9][A-Z0-9]{3}[0-9] or [A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2}
    pattern = r"^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2})$"
    
    if not re.match(pattern, uniprot_id.upper()):
        return False, f"Invalid UniProt ID format: {uniprot_id}"
    
    return True, None


def validate_pdb_id(pdb_id: str) -> tuple[bool, Optional[str]]:
    """
    Validate a PDB ID.
    
    Args:
        pdb_id: PDB ID to validate (e.g., "1ABC")
    
    Returns:
        Tuple of (is_valid, error_message)
    """
    pattern = r"^[0-9][A-Za-z0-9]{3}$"
    
    if not re.match(pattern, pdb_id):
        return False, f"Invalid PDB ID format (expected 4 characters, got {pdb_id})"
    
    return True, None


def validate_ontology(ontology: str) -> tuple[bool, Optional[str]]:
    """
    Validate a GO ontology code.
    
    Args:
        ontology: Ontology code (MF, BP, or CC)
    
    Returns:
        Tuple of (is_valid, error_message)
    """
    valid_ontologies = {"MF", "BP", "CC"}
    
    if ontology.upper() not in valid_ontologies:
        return False, f"Invalid ontology (expected MF, BP, or CC, got {ontology})"
    
    return True, None
